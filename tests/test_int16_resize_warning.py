from pathlib import Path

from tinyseek.deploy.stage import int16_resize_ops, warn_int16_resize

S8 = """graph main_graph (
  %input[INT8, 1x192x256x3], exponents: [-6]
) {
  %/model/Resize_output_0 = Resize[coordinate_transformation_mode = 'asymmetric', mode = 'nearest', quant_type = 'S8'](%a, %, %b)
  %/model/Add_output_0 = Add[quant_type = 'S8'](%c, %/model/Resize_output_0)
  %/model/Conv_output_0 = Conv[group = 24, quant_type = 'S16'](%d, %w)
  return %out
}
"""
S16 = S8.replace("mode = 'nearest', quant_type = 'S8'", "mode = 'nearest', quant_type = 'S16'")


def test_int8_resize_is_fine_even_with_int16_convs():
    assert int16_resize_ops(S8) == []


def test_int16_resize_is_reported(capsys):
    assert int16_resize_ops(S16) == ["/model/Resize_output_0"]
    assert warn_int16_resize(Path("some/run"), S16) == ["/model/Resize_output_0"]
    assert "WARNING some/run" in capsys.readouterr().out


def test_no_warning_without_int16_resize(capsys):
    assert warn_int16_resize(Path("some/run"), S8) == []
    assert capsys.readouterr().out == ""
