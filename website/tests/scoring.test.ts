import assert from 'node:assert/strict';
import {test} from 'node:test';
import {choiceConfidence, decide, softmax} from '../src/components/scoring.ts';

// Expected values printed by `dotnet run --project samples/Dispatch -- --check true`.
const basis = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];
const near = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-6, `${actual} != ${expected}`);

test('one clear feature matches the .NET heuristic head', () => {
  const answer = decide([1, 0, 0], basis, 0);
  near(answer.confidence, 0.999973716319335);
  near(answer.none, 2.622997063655062e-5);
  assert.equal(answer.answer, 0);
});

test('two tied features match the .NET heuristic head and abstain', () => {
  const answer = decide([1, 1, 0], basis, 1);
  near(answer.probabilities[0], 0.4882700791471928);
  near(answer.none, 0.023457678086623485);
  assert.equal(answer.answer, null);
});

test('confidence matches the scripted Cider fallback', () => {
  near(choiceConfidence(softmax([4, 1])), 0.9051482536448663);
});
