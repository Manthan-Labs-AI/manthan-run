import { describe, expect, test } from "bun:test";
import {
  isOmniAudioContentDelta,
  stripLeakedOmniAudioFromText,
  stripMultimodalContentParts,
} from "./strip-multimodal-messages";

describe("stripMultimodalContentParts", () => {
  test("keeps text parts", () => {
    const out = stripMultimodalContentParts([
      {
        role: "user",
        content: [
          { type: "text", text: "hi" },
          { type: "image_url", image_url: { url: "x" } },
        ],
      },
    ]) as Array<{ content: unknown }>;
    expect(out[0]?.content).toBe("hi");
  });

  test("drops audio/video parts", () => {
    const out = stripMultimodalContentParts([
      {
        role: "user",
        content: [
          { type: "text", text: "listen" },
          { type: "input_audio", input_audio: { data: "xx" } },
        ],
      },
    ]) as Array<{ content: unknown }>;
    expect(out[0]?.content).toBe("listen");
  });
});

describe("Omni audio leak guards", () => {
  test("detects modality=audio and WAV base64", () => {
    expect(isOmniAudioContentDelta("hello")).toBe(false);
    expect(isOmniAudioContentDelta("xx", "audio")).toBe(true);
    expect(
      isOmniAudioContentDelta(
        "UklGRs43AABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0Yao3AAAFAP3/",
      ),
    ).toBe(true);
  });

  test("stripLeakedOmniAudioFromText cuts mid-reply WAV", () => {
    const text =
      "Subject: Hello\n\nDear customer,UklGRs43AABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0Yao3AAAFAP3/";
    expect(stripLeakedOmniAudioFromText(text)).toBe(
      "Subject: Hello\n\nDear customer,",
    );
  });
});
