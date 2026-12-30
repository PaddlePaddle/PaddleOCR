import { describe, expect, it } from "vitest";

import { extractInferenceModelName, parseScaleValue } from "./common";

describe("model common edge hardening", () => {
  it("falls back for non-finite, blank, and malformed scale values", () => {
    const fallback = 0.125;
    const invalidValues: unknown[] = [
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.NEGATIVE_INFINITY,
      "",
      "   ",
      "\t",
      "Infinity",
      "NaN",
      "1e999",
      "abc",
      "2/0",
      null,
      undefined,
      {},
      [1, 2]
    ];
    for (const raw of invalidValues) {
      expect(parseScaleValue(raw, fallback)).toBe(fallback);
    }
  });

  it("keeps finite numeric and fractional scale parsing", () => {
    expect(parseScaleValue(0.5, 1)).toBe(0.5);
    expect(parseScaleValue(0, 1)).toBe(0);
    expect(parseScaleValue("1/255", 1)).toBeCloseTo(1 / 255);
    expect(parseScaleValue("1./2.", 1)).toBeCloseTo(0.5);
    expect(parseScaleValue(" 1 / 4 ", 1)).toBeCloseTo(0.25);
  });

  it("handles cyclic YAML anchors without overflowing", () => {
    const cyclic = "a: &a\n  b: *a\n";
    expect(() => extractInferenceModelName(cyclic)).not.toThrow();
    expect(extractInferenceModelName(cyclic)).toBeNull();
    expect(extractInferenceModelName("a: &a\n  model_name: det\n  b: *a\n")).toBe("det");
  });
});
