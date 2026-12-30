import { describe, expect, it } from "vitest";

import { resolvePaddleOCROptions } from "../pipelines/ocr/shared";
import { getModelEntryPath, normalizeModelAsset } from "./model-asset";

describe("model asset lookup hardening", () => {
  it("rejects Object.prototype property names as built-in model references", () => {
    for (const key of ["toString", "constructor", "hasOwnProperty", "__proto__", "valueOf"]) {
      expect(() => normalizeModelAsset("det", key)).toThrow(/unknown model asset/i);
      expect(getModelEntryPath(key)).toBeNull();
    }
  });

  it("rejects Object.prototype model names on the public pipeline selection path", () => {
    for (const key of ["toString", "constructor", "__proto__"]) {
      expect(() =>
        resolvePaddleOCROptions({
          textDetectionModelName: key,
          textRecognitionModelName: "PP-OCRv5_mobile_rec"
        })
      ).toThrow(/unknown model asset/i);
    }
  });

  it("rejects blank explicit asset urls", () => {
    expect(() => normalizeModelAsset("det", { url: "   " })).toThrow(/must define url/i);
    expect(() => normalizeModelAsset("det", { url: "" })).toThrow(/must define url/i);
  });

  it("still resolves built-in and descriptor assets", () => {
    expect(normalizeModelAsset("det", "PP-OCRv5_mobile_det").url).toMatch(/\.tar$/);
    expect(normalizeModelAsset("det", { url: "/det.tar" }).url).toBe("/det.tar");
    expect(getModelEntryPath("model")).toBe("inference.onnx");
    expect(getModelEntryPath("config")).toBe("inference.yml");
  });
});
