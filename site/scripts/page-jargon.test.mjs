import assert from "node:assert/strict";
import { test } from "node:test";
import { pageJargon } from "./page-jargon.mjs";

const machines = [{
  models: [{
    checkpoint: "4-bit MLX SafeTensors",
    seriesCheckpoint: { vf: "ExampleOrg/Model.NAX", unused: "ExampleOrg/Model.PLE" },
    runs: {
      1: { vf: {} },
      4: { vf: { checkpoint: "ExampleOrg/oQ4e" } },
    },
    scaling: {
      1: {
        vf: [
          null,
          { checkpoint: "ExampleOrg/Model.MTP" },
          { aborted: true, checkpoint: "ExampleOrg/Model.QSA" },
        ],
      },
      4: { vf: [{ checkpoint: "Org.One/Model.GDN + Org_Two/Model.ULP" }] },
    },
  }],
}];

test("accepts exact public checkpoint labels from table rows, curves and series fallbacks", () => {
  const html = "<span>ExampleOrg/oQ4e</span><span> ExampleOrg/Model.MTP </span>" +
    "<span>ExampleOrg/Model.NAX</span><span>Org.One/Model.GDN + Org_Two/Model.ULP</span>";
  assert.deepEqual(pageJargon(html, machines), []);
});

test("still checks prose and punctuated or extended checkpoint names", () => {
  const html = '<span class="t-ckpt">ExampleOrg/oQ4e</span><p>ExampleOrg/oQ4e is the checkpoint</p>' +
    '<span class="t-ckpt">ExampleOrg/Model.MTP, NAX</span><span>ExampleOrg/Model.MTP/file</span>';
  assert.deepEqual(pageJargon(html, machines), ["MTP", "NAX", "oQ4e"]);
});

test("still checks repo-like text outside the projected checkpoint labels", () => {
  const html = "<span>AnotherOrg/oQ4e</span><span>ExampleOrg/Model.PLE</span>" +
    "<span>ExampleOrg/Model.QSA</span><span>Org.One/Model.GDN</span>";
  assert.deepEqual(pageJargon(html, machines), ["QSA", "GDN", "PLE", "oQ4e"]);
});

test("still checks a projected label that does not match the public checkpoint format", () => {
  const label = "ExampleOrg/Model.MTP/weights";
  const invalid = [{ models: [{ runs: { 1: { vf: { checkpoint: label } } } }] }];
  assert.deepEqual(pageJargon(`<span>${label}</span>`, invalid), ["MTP"]);
});
