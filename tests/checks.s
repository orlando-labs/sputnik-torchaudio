package torchaudio.checks_test

export check, near

def check(value, message): raise ValueError(message) unless value

def near(actual, expected, tolerance, message):
  check(actual.shape == expected.shape, "#{message}: shape")
  error = (actual - expected).abs.sum.item
  check(error <= tolerance, "#{message}: error=#{error}")
