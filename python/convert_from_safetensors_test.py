"""Unit tests for EmbeddingGemma 2 export in convert_from_safetensors."""

import contextlib
import csv
import io
import json
import os
import struct
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
import numpy as np

from compression.python import compression
from python import configs
from python import convert_from_safetensors


def _write_safetensors(path, tensors):
  """Writes a minimal safetensors file from {name: np.ndarray}."""
  header = {}
  chunks = []
  offset = 0
  for name, arr in tensors.items():
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    raw = arr_f32.tobytes()
    header[name] = {
        "dtype": "F32",
        "shape": list(arr_f32.shape),
        "data_offsets": [offset, offset + len(raw)],
    }
    chunks.append(raw)
    offset += len(raw)
  header_bytes = json.dumps(header).encode("utf-8")
  with open(path, "wb") as f:
    f.write(struct.pack("<Q", len(header_bytes)))
    f.write(header_bytes)
    for chunk in chunks:
      f.write(chunk)


def _fill(shape, val):
  return np.full(shape, val, dtype=np.float32)


def _make_eg2_tensors(
    num_layers=2,
    include_proj=True,
    include_vit=False,
    include_distractors=False,
    vit_prefix="model.vision_tower.",
    embed_vision_prefix="model.embed_vision.",
    vit_linear_suffix=".linear.weight",
    pos_emb_2d=False,
):
  vocab, dim, hidden, head_dim, n_heads, n_kv = 16, 32, 64, 8, 4, 2
  prefix = "model.language_model."
  tensors = {
      f"{prefix}embed_tokens.weight": _fill((vocab, dim), 0.1),
      f"{prefix}norm.weight": _fill((dim,), 1.0),
  }
  if include_proj:
    tensors[f"{prefix}embedding_projection.weight"] = _fill((16, dim), 0.1)
  for i in range(num_layers):
    p = f"{prefix}layers.{i}."
    tensors[f"{p}self_attn.q_norm.weight"] = _fill((head_dim,), 1.0)
    tensors[f"{p}self_attn.k_norm.weight"] = _fill((head_dim,), 1.0)
    tensors[f"{p}self_attn.q_proj.weight"] = _fill(
        (n_heads * head_dim, dim), 0.1
    )
    tensors[f"{p}self_attn.k_proj.weight"] = _fill((n_kv * head_dim, dim), 0.1)
    tensors[f"{p}self_attn.v_proj.weight"] = _fill((n_kv * head_dim, dim), 0.1)
    tensors[f"{p}self_attn.o_proj.weight"] = _fill(
        (dim, n_heads * head_dim), 0.1
    )
    tensors[f"{p}mlp.gate_proj.weight"] = _fill((hidden, dim), 0.1)
    tensors[f"{p}mlp.up_proj.weight"] = _fill((hidden, dim), 0.1)
    tensors[f"{p}mlp.down_proj.weight"] = _fill((dim, hidden), 0.1)
    tensors[f"{p}input_layernorm.weight"] = _fill((dim,), 1.0)
    tensors[f"{p}post_attention_layernorm.weight"] = _fill((dim,), 1.0)
    tensors[f"{p}pre_feedforward_layernorm.weight"] = _fill((dim,), 1.0)
    tensors[f"{p}post_feedforward_layernorm.weight"] = _fill((dim,), 1.0)
  if include_vit:
    vit_dim, vit_hidden, vit_heads, vit_head_dim = 16, 32, 2, 8
    tensors[f"{vit_prefix}patch_embedder.input_proj.weight"] = _fill(
        (vit_dim, 3 * 4 * 4), 0.1
    )
    if pos_emb_2d:
      pos_emb = np.arange(16 * vit_dim, dtype=np.float32).reshape(16, vit_dim)
    else:
      # Distinct value per (axis, pos, dim) to verify permute(1, 0, 2).
      axes = np.arange(2, dtype=np.float32)[:, None, None] * 1000.0
      positions = np.arange(8, dtype=np.float32)[None, :, None] * 100.0
      dims = np.arange(vit_dim, dtype=np.float32)[None, None, :]
      pos_emb = axes + positions + dims
    tensors[f"{vit_prefix}patch_embedder.position_embedding_table"] = pos_emb
    tensors[f"{embed_vision_prefix}embedding_projection.weight"] = _fill(
        (dim, vit_dim), 0.1
    )
    for i in range(2):
      vp = f"{vit_prefix}encoder.layers.{i}."
      tensors[f"{vp}self_attn.q_proj{vit_linear_suffix}"] = _fill(
          (vit_heads * vit_head_dim, vit_dim), 0.1
      )
      k_vals = (
          1000.0
          + np.arange(vit_heads * vit_head_dim * vit_dim, dtype=np.float32)
      ).reshape(vit_heads * vit_head_dim, vit_dim)
      v_vals = (
          2000.0
          + np.arange(vit_heads * vit_head_dim * vit_dim, dtype=np.float32)
      ).reshape(vit_heads * vit_head_dim, vit_dim)
      tensors[f"{vp}self_attn.k_proj{vit_linear_suffix}"] = k_vals
      tensors[f"{vp}self_attn.v_proj{vit_linear_suffix}"] = v_vals
      tensors[f"{vp}self_attn.o_proj{vit_linear_suffix}"] = _fill(
          (vit_dim, vit_heads * vit_head_dim), 0.1
      )
      tensors[f"{vp}mlp.gate_proj{vit_linear_suffix}"] = _fill(
          (vit_hidden, vit_dim), 0.1
      )
      tensors[f"{vp}mlp.up_proj{vit_linear_suffix}"] = _fill(
          (vit_hidden, vit_dim), 0.1
      )
      tensors[f"{vp}mlp.down_proj{vit_linear_suffix}"] = _fill(
          (vit_dim, vit_hidden), 0.1
      )
      norm_ramp = 1.25 + np.arange(vit_dim, dtype=np.float32) * 0.01
      qk_ramp = 1.5 + np.arange(vit_head_dim, dtype=np.float32) * 0.05
      tensors[f"{vp}input_layernorm.weight"] = norm_ramp
      tensors[f"{vp}post_attention_layernorm.weight"] = norm_ramp + 0.1
      tensors[f"{vp}pre_feedforward_layernorm.weight"] = norm_ramp + 0.2
      tensors[f"{vp}post_feedforward_layernorm.weight"] = norm_ramp + 0.3
      tensors[f"{vp}self_attn.q_norm.weight"] = qk_ramp
      tensors[f"{vp}self_attn.k_norm.weight"] = qk_ramp + 0.1
  if include_distractors:
    tensors["model.vision_tower.layers.0.input_layernorm.weight"] = _fill(
        (dim,), 1.0
    )
    tensors["model.embed_vision.embedding_projection.weight"] = _fill(
        (dim, 16), 0.1
    )
    tensors["model.audio_tower.layers.0.input_layernorm.weight"] = _fill(
        (dim,), 1.0
    )
    tensors["model.embed_audio.embedding_projection.weight"] = _fill(
        (dim, 16), 0.1
    )
  return tensors


def _read_metadata_shapes(csv_path):
  shapes = {}
  with open(csv_path, "r") as f:
    for row in csv.reader(f):
      sbs_name = row[0].split("::")[1]
      shapes[sbs_name] = row[2]
  return shapes


class _RecordingSbsWriter:
  """Wraps compression.SbsWriter to record inserted float32 arrays."""

  def __init__(self, real_writer, recorded):
    self._real = real_writer
    self._recorded = recorded

  def insert(self, name, value, packed, info):
    self._recorded[name] = np.array(value, copy=True)
    self._real.insert(name, value, packed, info)

  def write(self, config, tokenizer_blob):
    self._real.write(config, tokenizer_blob)


class ConvertFromSafetensorsTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    self._tokenizer = os.path.join(
        self.create_tempdir().full_path, "tokenizer.json"
    )
    with open(self._tokenizer, "w", encoding="utf-8") as f:
      json.dump(
          {
              "model": {
                  "type": "BPE",
                  "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "a": 3},
                  "merges": [],
              },
              "added_tokens": [],
          },
          f,
      )

  def test_embeddinggemma2_vision_export_shapes_dtypes_and_transforms(self):
    tensors = _make_eg2_tensors(include_vit=True)
    for model_spec, expected_llm_type in (
        ("embeddinggemma2-bf16-pt", configs.Type.kBF16),
        ("embeddinggemma2-sfp-pt", configs.Type.kSFP),
        ("embeddinggemma2-q4_0-pt", configs.Type.kQ4_0),
        ("embeddinggemma2-mxfp4-pt", configs.Type.kMXFP4),
    ):
      with self.subTest(model_spec=model_spec):
        tmpdir = self.create_tempdir().full_path
        st_path = os.path.join(tmpdir, "model.safetensors")
        sbs_path = os.path.join(tmpdir, "out.sbs")
        csv_path = os.path.join(tmpdir, "meta.csv")
        _write_safetensors(st_path, tensors)

        recorded = {}
        real_writer_cls = compression.SbsWriter
        stdout = io.StringIO()
        with (
            contextlib.redirect_stdout(stdout),
            mock.patch.object(
                convert_from_safetensors.compression,
                "SbsWriter",
                side_effect=lambda p, cls=real_writer_cls, rec=recorded: (
                    _RecordingSbsWriter(cls(p), rec)
                ),
            ),
        ):
          convert_from_safetensors.export_gemma4_lm_sbs(
              model_spec, st_path, self._tokenizer, csv_path, sbs_path
          )
        self.assertNotIn("WARNING: leftover params", stdout.getvalue())

        self.assertTrue(os.path.exists(sbs_path))
        shapes = _read_metadata_shapes(csv_path)
        self.assertEqual(shapes["default_proj"], "(16, 32)")
        self.assertEqual(shapes["img_emb_kernel"], "(16, 48)")
        self.assertEqual(shapes["img_pos_emb"], "(16, 16)")
        self.assertEqual(shapes["img_head_kernel"], "(32, 16)")
        # vit_att_ein must be 2D (vit_dim, vit_heads * vit_head_dim) so
        # SbsWriter preserves rows=vit_dim to match TensorInfoRegistry's
        # cols_take_extra_dims.
        self.assertEqual(shapes["vit_att_ein_0"], "(16, 16)")
        self.assertEqual(shapes["vit_qkv1_w_0"], "(16, 16)")
        self.assertEqual(shapes["vit_qkv2_w_1"], "(32, 16)")
        self.assertEqual(shapes["vit_gate_ein_0"], "(2, 32, 16)")
        self.assertEqual(shapes["vit_linear_w_1"], "(16, 32)")

        # Verify packed dtypes and dimensions directly from the written .sbs.
        reader = compression.SbsReader(sbs_path)
        for name in (
            "img_pos_emb",
            "vit_pr_att_0",
            "vit_po_att_0",
            "vit_pr_ff_0",
            "vit_po_ff_1",
            "vit_q_norm_0",
            "vit_key_norm_1",
            "c_final_norm",
            "pre_att_ns_0",
        ):
          mat = reader.find_mat(name)
          self.assertIsNotNone(mat, msg=f"Missing tensor {name}")
          self.assertEqual(mat.type, configs.Type.kF32, msg=name)

        for name, expected_rc in (
            ("default_proj", (16, 32)),
            ("img_emb_kernel", (16, 48)),
            ("img_head_kernel", (32, 16)),
        ):
          mat = reader.find_mat(name)
          self.assertIsNotNone(mat, msg=f"Missing tensor {name}")
          self.assertEqual(mat.type, configs.Type.kBF16, msg=name)
          self.assertEqual((mat.rows, mat.cols), expected_rc, msg=name)

        for name, expected_rc in (
            ("vit_att_ein_0", (16, 16)),
            ("vit_qkv1_w_0", (16, 16)),
            ("vit_qkv2_w_1", (32, 16)),
            ("vit_gate_ein_0", (64, 16)),
            ("vit_linear_w_1", (16, 32)),
        ):
          mat = reader.find_mat(name)
          self.assertIsNotNone(mat, msg=f"Missing tensor {name}")
          self.assertEqual(mat.type, expected_llm_type, msg=name)
          self.assertEqual((mat.rows, mat.cols), expected_rc, msg=name)

        for name in ("qkv_ein_0", "gating_ein_0", "linear_w_0"):
          mat = reader.find_mat(name)
          self.assertIsNotNone(mat, msg=f"Missing tensor {name}")
          self.assertEqual(mat.type, expected_llm_type, msg=name)

        # Verify 3D pos_emb permute(1, 0, 2).reshape(-1, vit_dim).
        raw_pos = tensors[
            "model.vision_tower.patch_embedder.position_embedding_table"
        ]
        expected_pos = np.transpose(raw_pos, (1, 0, 2)).reshape(-1, 16)
        np.testing.assert_allclose(
            recorded["img_pos_emb"].reshape(16, 16), expected_pos
        )

        # Verify ViT K-V head interleaving in vit_qkv2_w_0.
        raw_k = tensors[
            "model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight"
        ].reshape(2, 8, 16)
        raw_v = tensors[
            "model.vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight"
        ].reshape(2, 8, 16)
        actual_kv = recorded["vit_qkv2_w_0"].reshape(2, 2, 8, 16)
        np.testing.assert_allclose(actual_kv[:, 0], raw_k)
        np.testing.assert_allclose(actual_kv[:, 1], raw_v)

        # Verify - 1.0 centering on ViT layernorms and QK norms.
        vp = "model.vision_tower.encoder.layers.0."
        np.testing.assert_allclose(
            recorded["vit_pr_att_0"],
            tensors[f"{vp}input_layernorm.weight"] - 1.0,
        )
        np.testing.assert_allclose(
            recorded["vit_po_ff_0"],
            tensors[f"{vp}post_feedforward_layernorm.weight"] - 1.0,
        )
        np.testing.assert_allclose(
            recorded["vit_q_norm_0"],
            tensors[f"{vp}self_attn.q_norm.weight"] - 1.0,
        )
        np.testing.assert_allclose(
            recorded["vit_key_norm_0"],
            tensors[f"{vp}self_attn.k_norm.weight"] - 1.0,
        )

  def test_embeddinggemma2_unprefixed_vit_and_weight_fallbacks(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    tensors = _make_eg2_tensors(
        include_vit=True,
        vit_prefix="vision_tower.",
        embed_vision_prefix="embed_vision.",
        vit_linear_suffix=".weight",
        pos_emb_2d=True,
    )
    _write_safetensors(st_path, tensors)

    recorded = {}
    real_writer_cls = compression.SbsWriter
    stdout = io.StringIO()
    with (
        contextlib.redirect_stdout(stdout),
        mock.patch.object(
            convert_from_safetensors.compression,
            "SbsWriter",
            side_effect=lambda p: _RecordingSbsWriter(
                real_writer_cls(p), recorded
            ),
        ),
    ):
      convert_from_safetensors.export_gemma4_lm_sbs(
          "embeddinggemma2-bf16-pt",
          st_path,
          self._tokenizer,
          csv_path,
          sbs_path,
      )
    self.assertNotIn("WARNING: leftover params", stdout.getvalue())

    reader = compression.SbsReader(sbs_path)
    for name in (
        "img_emb_kernel",
        "img_pos_emb",
        "img_head_kernel",
        "vit_qkv1_w_0",
        "vit_qkv2_w_0",
        "vit_att_ein_0",
        "vit_gate_ein_0",
        "vit_linear_w_0",
    ):
      self.assertIsNotNone(reader.find_mat(name), msg=f"Missing tensor {name}")
    np.testing.assert_allclose(
        recorded["img_pos_emb"].reshape(16, 16),
        tensors["vision_tower.patch_embedder.position_embedding_table"],
    )

  def test_embeddinggemma2_lm_ignores_non_llm_towers(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    _write_safetensors(st_path, _make_eg2_tensors(include_distractors=True))

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
      convert_from_safetensors.export_gemma4_lm_sbs(
          "embeddinggemma2-lm-bf16-pt",
          st_path,
          self._tokenizer,
          csv_path,
          sbs_path,
      )
    self.assertNotIn("WARNING: leftover params", stdout.getvalue())
    shapes = _read_metadata_shapes(csv_path)
    self.assertIn("default_proj", shapes)
    self.assertIn("qkv_ein_0", shapes)
    self.assertIn("qkv_ein_1", shapes)
    self.assertNotIn("qkv_ein_2", shapes)
    self.assertNotIn("img_emb_kernel", shapes)

  def test_embeddinggemma2_missing_projection_fails_fast(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    _write_safetensors(st_path, _make_eg2_tensors(include_proj=False))

    with self.assertRaises(KeyError):
      convert_from_safetensors.export_gemma4_lm_sbs(
          "embeddinggemma2-lm-bf16-pt",
          st_path,
          self._tokenizer,
          csv_path,
          sbs_path,
      )

  def test_embeddinggemma2_invalid_vit_shapes_fail_fast(self):
    # Transposed 3D pos_emb (pos_size, 2, vit_dim) instead of
    # (2, pos_size, vit_dim).
    with self.subTest("bad_3d_pos_emb"):
      tmpdir = self.create_tempdir().full_path
      st_path = os.path.join(tmpdir, "model.safetensors")
      tensors = _make_eg2_tensors(include_vit=True)
      tensors["model.vision_tower.patch_embedder.position_embedding_table"] = (
          _fill((8, 2, 16), 0.1)
      )
      _write_safetensors(st_path, tensors)
      with self.assertRaises(AssertionError):
        convert_from_safetensors.export_gemma4_lm_sbs(
            "embeddinggemma2-bf16-pt",
            st_path,
            self._tokenizer,
            os.path.join(tmpdir, "meta.csv"),
            os.path.join(tmpdir, "out.sbs"),
        )

    # Zero ViT encoder layers.
    with self.subTest("zero_vit_layers"):
      tmpdir = self.create_tempdir().full_path
      st_path = os.path.join(tmpdir, "model.safetensors")
      tensors = {
          k: v
          for k, v in _make_eg2_tensors(include_vit=True).items()
          if "vision_tower.encoder.layers." not in k
      }
      _write_safetensors(st_path, tensors)
      with self.assertRaises(AssertionError):
        convert_from_safetensors.export_gemma4_lm_sbs(
            "embeddinggemma2-bf16-pt",
            st_path,
            self._tokenizer,
            os.path.join(tmpdir, "meta.csv"),
            os.path.join(tmpdir, "out.sbs"),
        )

  def test_embeddinggemma2_missing_vit_fails_fast(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    _write_safetensors(st_path, _make_eg2_tensors(include_vit=False))

    with self.assertRaises(KeyError):
      convert_from_safetensors.export_gemma4_lm_sbs(
          "embeddinggemma2-bf16-pt",
          st_path,
          self._tokenizer,
          os.path.join(tmpdir, "meta.csv"),
          os.path.join(tmpdir, "out.sbs"),
      )

  def test_main_routes_embeddinggemma2(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    _write_safetensors(st_path, _make_eg2_tensors(include_vit=True))

    with flagsaver.flagsaver(
        model_specifier="embeddinggemma2-bf16-pt",
        load_path=st_path,
        tokenizer_file=self._tokenizer,
        metadata_file=csv_path,
        sbs_file=sbs_path,
    ):
      convert_from_safetensors.main(["convert_from_safetensors"])

    reader = compression.SbsReader(sbs_path)
    self.assertIsNotNone(reader.find_mat("img_emb_kernel"))
    self.assertIsNotNone(reader.find_mat("default_proj"))


if __name__ == "__main__":
  absltest.main()
