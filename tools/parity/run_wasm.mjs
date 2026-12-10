// Run the parity script through the web build and print one normalized result per call (JSON
// lines), in the same normal form as run_c.py (tools/parity/README.md).
//
//   node tools/parity/run_wasm.mjs <wasm-pack output dir> <model dir> ops.json > wasm.jsonl
//
// A call the C ABI answers without a status (transliterate, alternatives, frequency,
// isProtected, generation, export) gives its C empty value when the web build throws, so the two
// compare on the same terms.

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [pkg, modelDir, opsPath] = process.argv.slice(2);
const m = await import(pathToFileURL(resolve(pkg, "obadh.js")).href);
m.initSync({ module: readFileSync(resolve(pkg, "obadh_bg.wasm")) });

const NAMES = [
  "bn.fst",
  "en_bn_loanwords.fst",
  "translit.bin",
  "obadh-lm.obnlm",
  "ranker.obrank",
  "bn_emoji.bin",
];
const { ops } = JSON.parse(readFileSync(opsPath, "utf8"));

const view = new DataView(new ArrayBuffer(4));
const f32 = (x) => {
  view.setFloat32(0, x, true);
  return view.getUint32(0, true).toString(16).padStart(8, "0");
};
const failure = (e) => {
  if (typeof e?.status !== "number") throw e;
  return { error: e.name };
};
const attempt = (fn, empty) => {
  try {
    return fn();
  } catch (e) {
    if (empty !== undefined && typeof e?.status === "number") return empty;
    return failure(e);
  }
};
const correction = (c) => ({
  text: c.text,
  source: c.source,
  editCost: c.editCost,
  romanRepairCost: c.romanRepairCost,
  frequency: c.frequency.toString(),
  confidence: c.confidence,
});
const offer = (g) =>
  g === null
    ? null
    : {
        index: g.index,
        source: g.source,
        editCost: g.editCost,
        romanRepairCost: g.romanRepairCost,
        frequency: g.frequency.toString(),
        confidence: g.confidence,
      };
const ranking = (r) => ({
  items: r.items.map((i) => ({
    text: i.text,
    literal: i.literal,
    proposed: i.proposed,
    generator: offer(i.generator),
    probability: i.probability === null ? null : f32(i.probability),
  })),
  none: r.none === null ? null : f32(r.none),
  probabilities: r.probabilities,
  rankerBoundElsewhere: r.rankerBoundElsewhere,
  noRanker: r.noRanker,
  noModel: r.noModel,
  gate: r.gate === null ? null : r.gate.map(correction),
});

const models = {}, stores = {}, sessions = {}, results = [];
const vars = { typing: "", before: "", literal: "" };
const text = (v) => (typeof v === "object" && v !== null ? vars[v.var] : v);
const out = [];

ops.forEach((o, i) => {
  let res;
  switch (o.op) {
    case "open": {
      const names = o.files === "all" ? NAMES : o.files;
      const files = {};
      for (const n of names) {
        const src = join(modelDir, n);
        if (!existsSync(src)) continue;
        files[n] = (o.junk ?? []).includes(n)
          ? new TextEncoder().encode("junk")
          : new Uint8Array(readFileSync(src));
      }
      res = attempt(() => {
        models[o.model] = m.Model.open(files);
        return { ok: true };
      });
      break;
    }
    case "parts":
      res = models[o.model].parts();
      break;
    case "fingerprint":
      res = models[o.model].fingerprint().toString();
      break;
    case "personal":
      stores[o.p] = new m.Personal();
      res = { ok: true };
      break;
    case "session":
      sessions[o.s] = o.p
        ? m.Session.withPersonal(models[o.model], stores[o.p])
        : new m.Session(models[o.model]);
      res = { ok: true };
      break;
    case "transliterate":
      res = attempt(() => m.transliterate(o.text), "");
      break;
    case "transliterate_lenient":
      res = attempt(() => m.transliterateLenient(o.text), "");
      break;
    case "transliterate_keys":
    case "commit":
      res = attempt(() => m.transliterateKeys(o.keys));
      if (o.op === "commit" && typeof res === "string") {
        vars.before = vars.typing;
        vars.literal = res;
        vars.typing += res + " ";
      }
      break;
    case "rank":
      res = attempt(() =>
        ranking(sessions[o.s].rank(text(o.committed), o.keys, o.mode, o.gate)),
      );
      break;
    case "suggest":
      res = attempt(() =>
        sessions[o.s]
          .suggest(text(o.committed), o.keys, o.limit, o.now)
          .map((w) => ({
            text: w.text,
            score: f32(w.score),
            personalEvidence: w.personalEvidence,
            offeredByModel: w.offeredByModel,
          })),
      );
      break;
    case "score":
      res = attempt(() =>
        sessions[o.s].score(text(o.committed), o.words).map((w) => ({
          logProbability: f32(w.logProbability),
          known: w.known,
          suppressed: w.suppressed,
        })),
      );
      break;
    case "sync":
      res = attempt(() => sessions[o.s].sync(text(o.committed)));
      break;
    case "learn":
      res = attempt(() => {
        const p = stores[o.p];
        const receipt = o.model
          ? p.learn(models[o.model], text(o.committed), text(o.word), o.event, o.now)
          : p.learnWithoutModel(text(o.committed), text(o.word), o.event, o.now);
        return receipt.toString();
      });
      break;
    case "unlearn": {
      const prior = o.receipt ?? results[o.receipt_of];
      const receipt = typeof prior === "string" ? BigInt(prior) : 0n;
      res = attempt(() => stores[o.p].unlearn(receipt));
      break;
    }
    case "detailed":
      res = attempt(() => models[o.model].detailed(o.keys, o.limit).map(correction));
      break;
    case "alternatives":
      res = attempt(() => models[o.model].alternatives(o.word, o.limit), []);
      break;
    case "frequency":
      res = attempt(() => models[o.model].frequency(o.word).toString(), "0");
      break;
    case "word_emoji":
      res = attempt(() => models[o.model].wordEmoji(text(o.text)));
      break;
    case "smiley":
      res = attempt(() => m.smiley(o.keys, o.mode));
      break;
    case "is_protected":
      res = attempt(() => stores[o.p].isProtected(o.word, o.now), false);
      break;
    case "restore":
      res = attempt(() => {
        stores[o.p].restoreProtection(o.word, o.score, o.updated, o.now);
        return { ok: true };
      });
      break;
    case "generation":
      res = stores[o.p].generation.toString();
      break;
    case "export": {
      const b = stores[o.p].export();
      res = { bytes: b.length, sha256: createHash("sha256").update(b).digest("hex") };
      break;
    }
    case "import": {
      const data =
        o.source === "junk" ? new TextEncoder().encode("junk") : stores[o.source].export();
      const marker = o.marker.startsWith("generation:")
        ? stores[o.marker.split(":")[1]].generation
        : BigInt(o.marker);
      res = attempt(() => {
        stores[o.p].import(data, marker, o.now);
        return { ok: true };
      });
      break;
    }
    case "clear":
      stores[o.p].clear(BigInt(o.generation));
      res = { ok: true };
      break;
    default:
      throw new Error(`unknown op ${o.op}`);
  }
  results.push(res);
  out.push(JSON.stringify({ i, op: o.op, result: res }));
});
process.stdout.write(out.join("\n") + "\n");
