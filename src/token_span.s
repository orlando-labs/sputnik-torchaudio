package torchaudio.token_span

export TokenSpan

class TokenSpan:
  attr var token
  attr var start
  attr var end
  attr var score

  def init(token:, start:, end:, score:):
    @token = token
    @start = start
    @end = end
    @score = score

  def count(): @end - @start
  def duration(): count

  def ==(other):
    TokenSpan === other and @token == other.token and @start == other.start and @end == other.end and @score == other.score
