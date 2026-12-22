import { describe, expect, test } from "bun:test";
import { IMAGE_OMITTED, redactImageData, redactImageDataInText } from "./redact-image-data";

const B64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAK0lEQVR4nO3BMQEAAADCoPVPbQwfoAAAAAAAAAAAAAAAAAAAAAAAAAAAAPgZ";
const URI = `data:image/png;base64,${B64}`;
const leaks = (v: unknown) => JSON.stringify(v).includes(B64.slice(10, 40));

describe("image data never reaches a stored record (21 Dec 2026)", () => {
  test("OpenAI parts: image_url object and string forms, input_image; the part and its type stay", () => {
    const msgs = [
      { role: "user", content: [{ type: "text", text: "what is this" }, { type: "image_url", image_url: { url: URI, detail: "high" } }] },
      { role: "user", content: "plain", content_parts: [{ type: "text", text: "x" }, { type: "image_url", image_url: { url: URI } }] },
      { role: "user", content: [{ type: "input_image", image_url: URI }] },
    ];
    const out = redactImageData(msgs);
    expect(leaks(out)).toBe(false);
    expect(out[0]!.content).toEqual([{ type: "text", text: "what is this" }, { type: "image_url", image_url: { url: IMAGE_OMITTED, detail: "high" } }]);
    expect((out[2]!.content as Array<Record<string, unknown>>)[0]).toEqual({ type: "input_image", image_url: IMAGE_OMITTED });
    // The input is unchanged.
    expect(leaks(msgs)).toBe(true);
  });

  test("Anthropic blocks, inside a tool_result too", () => {
    const body = {
      messages: [
        { role: "user", content: [{ type: "image", source: { type: "base64", media_type: "image/png", data: B64 } }] },
        { role: "user", content: [{ type: "tool_result", tool_use_id: "t1", content: [{ type: "image", source: { type: "base64", media_type: "image/jpeg", data: B64 } }] }] },
      ],
    };
    const out = redactImageData(body);
    expect(leaks(out)).toBe(false);
    expect(JSON.stringify(out)).toContain('"media_type":"image/jpeg"');
  });

  test("text: data URIs, serialized JSON in either key order, escaped once; text without images unchanged", () => {
    expect(redactImageDataInText(`see ${URI} here`)).toBe(`see ${IMAGE_OMITTED} here`);
    const json = JSON.stringify({ type: "image", source: { type: "base64", media_type: "image/png", data: B64 } });
    expect(redactImageDataInText(json)).not.toContain(B64.slice(10, 40));
    const reversed = `{"data":"${B64}","media_type":"image/png","type":"base64"}`;
    expect(redactImageDataInText(reversed)).not.toContain(B64.slice(10, 40));
    const escaped = JSON.stringify(json);
    expect(redactImageDataInText(escaped)).not.toContain(B64.slice(10, 40));
    const plain = JSON.stringify({ messages: [{ role: "user", content: "Say ok. base64 is an encoding." }] });
    expect(redactImageDataInText(plain)).toBe(plain);
    expect(redactImageData({ a: 1, b: [true, null, "x"] })).toEqual({ a: 1, b: [true, null, "x"] });
  });
});
