package torchaudio.alignment

from torchaudio.token_span import TokenSpan

export merge_tokens, TokenSpan, edit_distance

def merge_tokens(tokens, scores, blank: 0):
  raise ValueError("tokens and scores must be equal-length vectors") unless tokens.rank == 1 and scores.rank == 1 and tokens.numel == scores.numel
  values = tokens.to_a
  spans = []
  start = 0
  while start < values.count:
    token = values[start]
    finish = start + 1
    while finish < values.count and values[finish] == token:
      finish += 1
    if token != blank:
      spans.push!(TokenSpan(token:, start:, end: finish, score: scores.narrow(0, start, finish - start).mean.item))
    start = finish
  spans

def edit_distance(seq1, seq2):
  left = if Str === seq1 then seq1.chars else seq1
  right = if Str === seq2 then seq2.chars else seq2
  previous = Array.of(right.count + 1): $it
  left.each_with_index |item, index|:
    current = Array.filled(right.count + 1, 0)
    current[0] = index + 1
    right.each_with_index |other, column|:
      cost = if item == other then 0 else 1
      current[column + 1] = Math.min(previous[column] + cost, Math.min(previous[column + 1] + 1, current[column] + 1))
    previous = current
  previous[-1]
