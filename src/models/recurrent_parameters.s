package torchaudio.models.recurrent_parameters

export recurrent_parameters

def recurrent_parameters(recurrent, prefix):
  result = {}
  recurrent.cells.count.times |index|:
    cell = recurrent.cells[index]
    layer = index // (if recurrent.bidirectional then 2 else 1)
    direction = if recurrent.bidirectional and index % 2 == 1 then "_reverse" else ""
    suffix = "_l#{layer}#{direction}"
    result["#{prefix}.weight_ih#{suffix}"] = cell.input_projection.weight
    result["#{prefix}.weight_hh#{suffix}"] = cell.hidden_projection.weight
    result["#{prefix}.bias_ih#{suffix}"] = cell.input_projection.bias
    result["#{prefix}.bias_hh#{suffix}"] = cell.hidden_projection.bias
  result
