#!/usr/bin/env node
/**
 * Verifies SignSpeak bundled model integrity, retired model non-resurrection,
 * and ISL vocabulary reviewStatus invariants.
 *
 * Exits with code 0 when all checks pass, or non-zero on any mismatch.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

function sha256Files(filePaths) {
  const hash = crypto.createHash('sha256');
  for (const fp of filePaths) {
    hash.update(fs.readFileSync(fp));
  }
  return hash.digest('hex');
}

let failures = 0;

function pass(msg) {
  console.log(`  [PASS] ${msg}`);
}

function fail(msg) {
  console.error(`  [FAIL] ${msg}`);
  failures += 1;
}

function checkActiveModel({ id, expectedVersion, expectedLabels, expectedHeldOutBySigner }) {
  const dir = path.join(ROOT, 'public', 'models', id);
  const modelJsonPath = path.join(dir, 'model.json');
  const weightsPath = path.join(dir, 'weights.bin');
  const metaPath = path.join(dir, 'metadata.json');
  const evalPath = path.join(dir, 'evaluation.json');

  for (const [label, fp] of [
    ['model.json', modelJsonPath],
    ['weights.bin', weightsPath],
    ['metadata.json', metaPath],
    ['evaluation.json', evalPath],
  ]) {
    if (!fs.existsSync(fp)) {
      fail(`${id}: missing required file ${label}`);
      return;
    }
  }

  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
  const evalJson = JSON.parse(fs.readFileSync(evalPath, 'utf8'));
  const actualHash = sha256Files([modelJsonPath, weightsPath]);

  if (meta.contentHash !== actualHash) {
    fail(`${id}: metadata.json contentHash (${meta.contentHash}) !== actual SHA-256 (${actualHash})`);
  } else if (evalJson.modelContentHash !== actualHash) {
    fail(
      `${id}: evaluation.json modelContentHash (${evalJson.modelContentHash}) !== actual SHA-256 (${actualHash})`,
    );
  } else {
    pass(`${id}: SHA-256 verified (${actualHash.slice(0, 16)}...)`);
  }

  if (meta.version !== expectedVersion || evalJson.modelVersion !== expectedVersion) {
    fail(
      `${id}: version mismatch (meta=${meta.version}, eval=${evalJson.modelVersion}, expected=${expectedVersion})`,
    );
  } else {
    pass(`${id}: version ${expectedVersion}`);
  }

  if (!Array.isArray(meta.labels) || meta.labels.length !== expectedLabels) {
    fail(`${id}: expected ${expectedLabels} labels, found ${meta.labels?.length ?? 0}`);
  } else {
    pass(`${id}: ${meta.labels.length} labels`);
  }

  if (Boolean(evalJson.heldOutBySigner) !== expectedHeldOutBySigner) {
    fail(
      `${id}: heldOutBySigner=${evalJson.heldOutBySigner} (expected ${expectedHeldOutBySigner})`,
    );
  } else {
    pass(`${id}: heldOutBySigner=${evalJson.heldOutBySigner}`);
  }
}

function checkRetiredModel(id) {
  const dir = path.join(ROOT, 'public', 'models', id);
  const modelJsonPath = path.join(dir, 'model.json');
  const weightsPath = path.join(dir, 'weights.bin');
  if (fs.existsSync(modelJsonPath) || fs.existsSync(weightsPath)) {
    fail(`${id}: retired model directory unexpectedly contains model.json or weights.bin`);
  } else {
    pass(`${id}: retired record only (no model.json or weights.bin)`);
  }
}

function checkIslVocabulary() {
  const vocabPath = path.join(ROOT, 'src', 'config', 'islVocabulary.json');
  if (!fs.existsSync(vocabPath)) {
    fail('src/config/islVocabulary.json is missing');
    return;
  }
  const vocab = JSON.parse(fs.readFileSync(vocabPath, 'utf8'));
  const entries = Array.isArray(vocab.entries) ? vocab.entries : [];
  if (entries.length !== 90) {
    fail(`src/config/islVocabulary.json expected 90 entries, found ${entries.length}`);
    return;
  }
  const validStatuses = new Set(['unreviewed', 'reviewed', 'needs-revision']);
  let unreviewedCount = 0;
  let invalidReviewed = 0;
  for (const entry of entries) {
    if (!validStatuses.has(entry.reviewStatus)) {
      fail(`ISL vocab "${entry.word}": invalid reviewStatus "${entry.reviewStatus}"`);
      return;
    }
    if (entry.reviewStatus === 'unreviewed') {
      unreviewedCount += 1;
    } else if (entry.reviewStatus === 'reviewed') {
      if (!entry.reviewedBy || !entry.reviewedAt) {
        invalidReviewed += 1;
      }
    }
  }
  if (invalidReviewed > 0) {
    fail(`src/config/islVocabulary.json has ${invalidReviewed} reviewed entries without reviewer metadata`);
  } else {
    pass(
      `src/config/islVocabulary.json: ${entries.length} entries (${unreviewedCount} unreviewed, ${entries.length - unreviewedCount} reviewed with provenance)`,
    );
  }
}

console.log('Verifying SignSpeak bundled models and vocabulary provenance...');
checkActiveModel({
  id: 'asl-static-v5',
  expectedVersion: '5.0.0',
  expectedLabels: 24,
  expectedHeldOutBySigner: true,
});
checkActiveModel({
  id: 'isl-dynamic-v2',
  expectedVersion: '2.0.0',
  expectedLabels: 50,
  expectedHeldOutBySigner: false,
});
checkRetiredModel('asl-static-v4');
checkRetiredModel('isl-dynamic-v1');
checkIslVocabulary();

const islStaticDir = path.join(ROOT, 'public', 'models', 'isl-static-v1');
if (!fs.existsSync(path.join(islStaticDir, 'model.json'))) {
  console.log('  [INFO] isl-static-v1: absent (optional ISL fingerspelling stays disabled by default)');
}

if (failures > 0) {
  console.error(`\nModel verification FAILED with ${failures} error(s).`);
  process.exit(1);
}
console.log('\nAll SignSpeak model integrity checks PASSED.');
