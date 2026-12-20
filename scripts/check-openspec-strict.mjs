#!/usr/bin/env node
// Strict OpenSpec validation with a ratchet for one rule.
//
// OpenSpec 1.15.0 promoted "Requirement text is very long (>500 characters)"
// from INFO to WARNING, and `--strict` fails on any warning. The limit is not
// configurable. Requirements that predate the upgrade are listed in
// `scripts/openspec-length-baseline.txt`; this script runs the normal strict
// validation and fails on every finding except that one warning for a listed
// requirement.
//
// The baseline only shrinks: a listed requirement that is no longer over the
// limit (or no longer exists) fails the check until its line is removed. Do
// not add lines for new requirements; keep them within the limit instead.

import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const baselinePath = join(root, 'scripts', 'openspec-length-baseline.txt');
const TOO_LONG = 'Requirement text is very long';

function loadBaseline() {
  return new Set(
    readFileSync(baselinePath, 'utf8')
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line && !line.startsWith('#')),
  );
}

function runValidation() {
  let stdout;
  try {
    stdout = execFileSync(
      'openspec',
      ['validate', '--all', '--strict', '--no-interactive', '--json'],
      { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
    );
  } catch (error) {
    // A failed validation exits non-zero but still prints the report.
    stdout = error.stdout;
    if (!stdout) throw error;
  }
  return JSON.parse(stdout);
}

// Requirement names of a main spec, in file order, skipping fenced code.
function specRequirementNames(specId) {
  const text = readFileSync(join(root, 'openspec', 'specs', specId, 'spec.md'), 'utf8');
  const names = [];
  let fenced = false;
  for (const line of text.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced;
    const match = fenced ? null : /^### Requirement:\s*(.+?)\s*$/.exec(line);
    if (match) names.push(match[1]);
  }
  return names;
}

// Baseline key for a too-long warning, or null when it cannot be attributed.
function baselineKey(item, issue) {
  if (item.type === 'spec') {
    const index = /^requirements\[(\d+)\]$/.exec(issue.path ?? '');
    const name = index && specRequirementNames(item.id)[Number(index[1])];
    return name ? `spec/${item.id}: ${name}` : null;
  }
  const delta = /^(?:ADDED|MODIFIED) "(.+)": /.exec(issue.message);
  return delta ? `change/${item.id}: ${delta[1]}` : null;
}

function classify(report, baseline) {
  const failures = [];
  const seen = new Set();
  for (const item of report.items) {
    for (const issue of item.issues ?? []) {
      if (issue.level === 'INFO') continue;
      const key = issue.message.includes(TOO_LONG) ? baselineKey(item, issue) : null;
      if (key && baseline.has(key)) {
        seen.add(key);
      } else {
        const where = key ?? `${item.type}/${item.id} ${issue.path ?? ''}`.trim();
        failures.push(`[${issue.level}] ${where}: ${issue.message}`);
      }
    }
  }
  const stale = [...baseline].filter((key) => !seen.has(key));
  return { failures, stale, grandfathered: seen.size };
}

function main() {
  const baseline = loadBaseline();
  const report = runValidation();
  const { failures, stale, grandfathered } = classify(report, baseline);

  for (const failure of failures) console.error(failure);
  for (const key of stale) {
    console.error(`[STALE] ${key}: no longer over the limit; remove it from the baseline`);
  }
  console.log(
    `OpenSpec strict: ${report.summary.totals.items} items, ` +
      `${failures.length} finding(s), ${grandfathered} grandfathered over-length ` +
      `requirement(s), ${stale.length} stale baseline line(s)`,
  );
  process.exit(failures.length || stale.length ? 1 : 0);
}

main();
