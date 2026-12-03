package torchaudio.arguments

export bind

# Python positional-or-keyword binding, used at construction/setup boundaries.
# Runtime DSP methods retain their direct calls and incur no binder overhead.
def bind(positional, keywords, names, defaults, positional_limit: null):
  keywords = keywords.transformed_keys: $it.to_str
  limit = if positional_limit == null then names.count else positional_limit
  raise TypeError("too many positional arguments") if positional.count > limit
  keywords.keys.each |name|:
    raise TypeError("unexpected keyword #{name}") unless names.include?(name)
  Array.of(names.count) |index|:
    name = names[index]
    if index < positional.count:
      raise TypeError("multiple values for #{name}") if keywords.has_key?(name)
      positional[index]
    elif keywords.has_key?(name):
      keywords[name]
    elif defaults.has_key?(name):
      defaults[name]
    else:
      raise TypeError("missing required argument #{name}")
