import { describe, expect, it } from "vitest";

import { extractTarEntries, pickTarEntry } from "./tar";

interface TarEntrySpec {
  name: string;
  content: string | Uint8Array;
  sizeField?: string;
}

function writeString(target: Uint8Array, offset: number, length: number, value: string): void {
  target.set(new TextEncoder().encode(value).slice(0, length), offset);
}

function writeOctal(target: Uint8Array, offset: number, length: number, value: number): void {
  const octal = value.toString(8).padStart(length - 1, "0");
  writeString(target, offset, length, `${octal}\0`);
}

function buildTar(entries: TarEntrySpec[], trailingZeroBlocks = 2): Uint8Array {
  const chunks: Uint8Array[] = [];
  for (const entry of entries) {
    const data =
      typeof entry.content === "string" ? new TextEncoder().encode(entry.content) : entry.content;
    const header = new Uint8Array(512);
    writeString(header, 0, 100, entry.name);
    writeString(header, 100, 8, "0000777");
    writeString(header, 108, 8, "0000000");
    writeString(header, 116, 8, "0000000");
    if (entry.sizeField !== undefined) {
      writeString(header, 124, 12, entry.sizeField);
    } else {
      writeOctal(header, 124, 12, data.length);
    }
    writeString(header, 136, 12, "00000000000");
    header[156] = "0".charCodeAt(0);
    writeString(header, 257, 6, "ustar");
    writeString(header, 263, 2, "00");
    for (let index = 148; index < 156; index += 1) {
      header[index] = 32;
    }
    const checksum = header.reduce((sum, value) => sum + value, 0);
    writeString(header, 148, 8, `${checksum.toString(8).padStart(6, "0")}\0 `);
    chunks.push(header, data);
    const remainder = data.length % 512;
    if (remainder !== 0) {
      chunks.push(new Uint8Array(512 - remainder));
    }
  }
  for (let index = 0; index < trailingZeroBlocks; index += 1) {
    chunks.push(new Uint8Array(512));
  }
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.length;
  }
  return out;
}

describe("tar extraction validation", () => {
  it("keeps returning an empty map for an empty archive", () => {
    expect(extractTarEntries(new Uint8Array(0)).size).toBe(0);
  });

  it("rejects truncation inside entry data instead of returning partial bytes", () => {
    const full = buildTar([{ name: "det/inference.onnx", content: new Uint8Array(16).fill(7) }]);
    const truncated = full.slice(0, 512 + 8);
    expect(() => extractTarEntries(truncated)).toThrow(/truncated/i);
  });

  it("rejects partial header blocks", () => {
    const full = buildTar([{ name: "det/inference.onnx", content: "onnx" }]);
    expect(() => extractTarEntries(full.slice(0, 100))).toThrow(/truncated/i);
  });

  it("rejects truncation inside entry padding records", () => {
    const full = buildTar([{ name: "det/inference.onnx", content: "abc" }]);
    expect(() => extractTarEntries(full.slice(0, 512 + 3 + 10))).toThrow(/truncated/i);
  });

  it("rejects malformed octal size fields", () => {
    const malformed = buildTar([
      { name: "det/inference.onnx", content: "abc", sizeField: "0000000abc\0" }
    ]);
    expect(() => extractTarEntries(malformed)).toThrow(/invalid tar size field/i);
  });

  it("rejects size fields that exceed the archive length", () => {
    const huge = buildTar([
      { name: "det/inference.onnx", content: "abc", sizeField: "777777777777" }
    ]);
    expect(() => extractTarEntries(huge)).toThrow(/truncated/i);
  });

  it("extracts complete entries after validation", () => {
    const tar = buildTar([
      { name: "det/inference.onnx", content: "onnx-bytes" },
      { name: "det/inference.yml", content: "yaml-bytes" }
    ]);
    const entries = extractTarEntries(tar);
    expect(new TextDecoder().decode(pickTarEntry(entries, "inference.onnx"))).toBe("onnx-bytes");
    expect(new TextDecoder().decode(pickTarEntry(entries, "inference.yml"))).toBe("yaml-bytes");
  });
});
