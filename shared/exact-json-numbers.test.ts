import { describe, expect, test } from "bun:test";
import { isExactNumber, numberFromText, parseAnthropicRequestJson, parseJsonExact, stringifyExact } from "./exact-json-numbers";
import { finalizeModelToolOutput } from "./tool-calling";
import { buildToolCallingContext } from "./tool-calling/pipeline";

const print = (text: string) => JSON.stringify(parseJsonExact(text));

describe("numbers a double cannot hold keep their digits", () => {
  test("whole numbers, decimals and exponents; alone, nested, negative", () => {
    for (const n of ["9007199254740993", "-1915883588174806058", "123456789012345678901234567890", "0.12345678901234567891", "1e400"]) {
      expect(print(n)).toBe(n);
      expect(print(`{"a":[${n},{"b":${n}}]}`)).toBe(`{"a":[${n},{"b":${n}}]}`);
    }
  });

  test("every other number is an ordinary number and prints as JSON.parse would print it", () => {
    for (const n of ["0", "-0", "7", "1.50", "1e3", "0.1", "9007199254740991", "9007199254740994", "1e21", "100000000000000000000000", "0.0000001000000000000", "5e-324"]) {
      expect(isExactNumber(parseJsonExact(n))).toBe(false);
      expect(print(`[${n}]`)).toBe(JSON.stringify(JSON.parse(`[${n}]`)));
    }
  });

  test("digits inside text are text, and bad JSON is still refused", () => {
    const text = `{"q":"id: 9007199254740993, [1915883588174806058"}`;
    expect(parseJsonExact(text)).toEqual(JSON.parse(text));
    expect(() => parseJsonExact(`{"id":9007199254740993`)).toThrow();
    expect(() => parseJsonExact(`{"id":09007199254740993}`)).toThrow();
  });

  test("a number read from text is exact or refused, never rounded", () => {
    expect(numberFromText("42")).toBe(42);
    expect(JSON.stringify(numberFromText("9007199254740993"))).toBe("9007199254740993");
    expect(numberFromText("009007199254740993")).toBeNull();
    expect(numberFromText("abc")).toBeNull();
  });

  test("an Anthropic request holds ordinary numbers only; tool inputs and results print the digits sent", () => {
    const text = `{"max_tokens":9007199254740993,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"x","input":{"id":9007199254740993}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":{"id":9007199254740993}}]}]}`;
    const body = parseAnthropicRequestJson(text) as { messages: Array<{ content: Array<{ input?: unknown; content?: unknown }> }> };
    expect(body).toEqual(JSON.parse(text));
    expect(structuredClone(body)).toEqual(JSON.parse(text));
    expect(stringifyExact(body.messages[1]?.content[0]?.input)).toBe(`{"id":9007199254740993}`);
    expect(stringifyExact(body.messages[2]?.content[0]?.content)).toBe(`{"id":9007199254740993}`);
  });
});

describe("the tool-call pipeline every own-machine answer goes through", () => {
  const ctx = (type: string | undefined, modelId = "qwen3-coder-30b-a3b") =>
    buildToolCallingContext({ modelId, tools: [{ type: "function", function: { name: "get_record", parameters: { type: "object", properties: { id: type ? { type } : {} }, required: ["id"] } } }] });
  const argsOf = (r: ReturnType<typeof finalizeModelToolOutput>) => (r.ok ? r.tool_calls.map((c) => c.function.arguments) : [r.message]);
  const native = (args: string, type: string | undefined) =>
    argsOf(finalizeModelToolOutput({ rawContent: "", nativeToolCalls: [{ id: "c", type: "function", function: { name: "get_record", arguments: args } }], ctx: ctx(type) }));
  const BIG = "1915883588174806058";

  test("a structured call, for each declared type", () => {
    for (const type of ["integer", "number", undefined]) expect(native(`{"id":${BIG}}`, type)).toEqual([`{"id":${BIG}}`]);
    // Converting to the declared type keeps working, on the digits as written.
    expect(native(`{"id":${BIG}}`, "string")).toEqual([`{"id":"${BIG}"}`]);
    expect(native(`{"id":"${BIG}"}`, "integer")).toEqual([`{"id":${BIG}}`]);
    expect(native(`{"id":[${BIG},7]}`, "string")).toEqual([`{"id":"${BIG},7"}`]);
    expect(native(`{"id":"42"}`, "integer")).toEqual([`{"id":42}`]);
  });

  test("odd places for such a number: the whole arguments, a list for a text field, the name of the call", () => {
    for (const type of ["integer", "string", "object", "array", "boolean", undefined]) {
      for (const args of [BIG, `[${BIG}]`, `{"id":[${BIG},null,{"a":${BIG}}]}`, `{"id":{"a":[${BIG}]}}`, `{"${BIG}":${BIG}}`]) expect(() => native(args, type)).not.toThrow();
    }
    const odd = [
      `<tool_call>${BIG}</tool_call>`,
      `<function_call><name>${BIG}</name><arguments>${BIG}</arguments></function_call>`,
      `<function_call><name>get_record</name><parameters>${BIG}</parameters></function_call>`,
      `<get_record><id>${BIG}</id></get_record>`,
      `{"name":"get_record","arguments":${BIG}}`,
      `<|START_ACTION|>[${BIG},{"tool_name":"get_record","parameters":${BIG}}]<|END_ACTION|>`,
    ];
    for (const modelId of ["qwen3-coder-30b-a3b", "north-mini-code", "gemma-4-31b", "laguna-xs-2.1", "devstral-small-2"]) {
      for (const raw of odd) expect(() => finalizeModelToolOutput({ rawContent: raw, ctx: ctx("integer", modelId) })).not.toThrow();
    }
  });

  test("a call the model wrote as markup: JSON, arg_key, XML and Gemma forms", () => {
    const markup = (raw: string, modelId?: string) => argsOf(finalizeModelToolOutput({ rawContent: raw, ctx: ctx("integer", modelId) }));
    const want = [`{"id":${BIG}}`];
    expect(markup(`<tool_call>{"name":"get_record","arguments":{"id":${BIG}}}</tool_call>`)).toEqual(want);
    expect(markup(`<tool_call>get_record<arg_key>id</arg_key><arg_value>${BIG}</arg_value></tool_call>`)).toEqual(want);
    expect(markup(`<function=get_record><parameter=id>${BIG}</parameter></function>`)).toEqual(want);
    expect(markup(`<|tool_call>call:get_record{id:${BIG}}<tool_call|>`, "gemma-4-31b")).toEqual(want);
  });
});
