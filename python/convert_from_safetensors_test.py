"""Unit tests for EmbeddingGemma 2 export in convert_from_safetensors."""

import csv
import json
import os
import struct

from absl.testing import absltest

from python import convert_from_safetensors


def _write_safetensors(path, tensors):
  """Writes a minimal safetensors file from {name: (shape, fill_value)}."""
  header = {}
  chunks = []
  offset = 0
  for name, (shape, val) in tensors.items():
    num_elems = 1
    for dim in shape:
      num_elems *= dim
    raw = struct.pack("<" + "f" * num_elems, *([float(val)] * num_elems))
    header[name] = {
        "dtype": "F32",
        "shape": list(shape),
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


def _make_eg2_tensors(
    num_layers=2,
    include_proj=True,
    include_vit=False,
    include_distractors=False,
):
  vocab, dim, hidden, head_dim, n_heads, n_kv = 16, 32, 64, 8, 4, 2
  prefix = "model.language_model."
  tensors = {
      f"{prefix}embed_tokens.weight": ((vocab, dim), 0.1),
      f"{prefix}norm.weight": ((dim,), 1.0),
  }
  if include_proj:
    tensors[f"{prefix}embedding_projection.weight"] = ((16, dim), 0.1)
  for i in range(num_layers):
    p = f"{prefix}layers.{i}."
    tensors[f"{p}self_attn.q_norm.weight"] = ((head_dim,), 1.0)
    tensors[f"{p}self_attn.k_norm.weight"] = ((head_dim,), 1.0)
    tensors[f"{p}self_attn.q_proj.weight"] = ((n_heads * head_dim, dim), 0.1)
    tensors[f"{p}self_attn.k_proj.weight"] = ((n_kv * head_dim, dim), 0.1)
    tensors[f"{p}self_attn.v_proj.weight"] = ((n_kv * head_dim, dim), 0.1)
    tensors[f"{p}self_attn.o_proj.weight"] = ((dim, n_heads * head_dim), 0.1)
    tensors[f"{p}mlp.gate_proj.weight"] = ((hidden, dim), 0.1)
    tensors[f"{p}mlp.up_proj.weight"] = ((hidden, dim), 0.1)
    tensors[f"{p}mlp.down_proj.weight"] = ((dim, hidden), 0.1)
    tensors[f"{p}input_layernorm.weight"] = ((dim,), 1.0)
    tensors[f"{p}post_attention_layernorm.weight"] = ((dim,), 1.0)
    tensors[f"{p}pre_feedforward_layernorm.weight"] = ((dim,), 1.0)
    tensors[f"{p}post_feedforward_layernorm.weight"] = ((dim,), 1.0)
  if include_vit:
    vit_dim, vit_hidden, vit_heads, vit_head_dim = 16, 32, 2, 8
    tensors["model.vision_tower.patch_embedder.input_proj.weight"] = (
        (vit_dim, 3 * 4 * 4),
        0.1,
    )
    tensors["model.vision_tower.patch_embedder.position_embedding_table"] = (
        (2, 8, vit_dim),
        0.1,
    )
    tensors["model.embed_vision.embedding_projection.weight"] = (
        (dim, vit_dim),
        0.1,
    )
    for i in range(2):
      vp = f"model.vision_tower.encoder.layers.{i}."
      tensors[f"{vp}self_attn.q_proj.linear.weight"] = (
          (vit_heads * vit_head_dim, vit_dim),
          0.1,
      )
      tensors[f"{vp}self_attn.k_proj.linear.weight"] = (
          (vit_heads * vit_head_dim, vit_dim),
          0.1,
      )
      tensors[f"{vp}self_attn.v_proj.linear.weight"] = (
          (vit_heads * vit_head_dim, vit_dim),
          0.1,
      )
      tensors[f"{vp}self_attn.o_proj.linear.weight"] = (
          (vit_dim, vit_heads * vit_head_dim),
          0.1,
      )
      tensors[f"{vp}mlp.gate_proj.linear.weight"] = ((vit_hidden, vit_dim), 0.1)
      tensors[f"{vp}mlp.up_proj.linear.weight"] = ((vit_hidden, vit_dim), 0.1)
      tensors[f"{vp}mlp.down_proj.linear.weight"] = ((vit_dim, vit_hidden), 0.1)
      tensors[f"{vp}input_layernorm.weight"] = ((vit_dim,), 1.0)
      tensors[f"{vp}post_attention_layernorm.weight"] = ((vit_dim,), 1.0)
      tensors[f"{vp}pre_feedforward_layernorm.weight"] = ((vit_dim,), 1.0)
      tensors[f"{vp}post_feedforward_layernorm.weight"] = ((vit_dim,), 1.0)
      tensors[f"{vp}self_attn.q_norm.weight"] = ((vit_head_dim,), 1.0)
      tensors[f"{vp}self_attn.k_norm.weight"] = ((vit_head_dim,), 1.0)
  if include_distractors:
    tensors["model.vision_tower.layers.0.input_layernorm.weight"] = (
        (dim,),
        1.0,
    )
    tensors["model.audio_tower.layers.0.input_layernorm.weight"] = ((dim,), 1.0)
  return tensors


def _read_metadata_shapes(csv_path):
  shapes = {}
  with open(csv_path, "r") as f:
    for row in csv.reader(f):
      sbs_name = row[0].split("::")[1]
      shapes[sbs_name] = row[2]
  return shapes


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

  def test_embeddinggemma2_vision_export_shapes(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    _write_safetensors(st_path, _make_eg2_tensors(include_vit=True))

    convert_from_safetensors.export_gemma4_lm_sbs(
        "embeddinggemma2-bf16-pt", st_path, self._tokenizer, csv_path, sbs_path
    )
    self.assertTrue(os.path.exists(sbs_path))
    shapes = _read_metadata_shapes(csv_path)
    self.assertEqual(shapes["default_proj"], "(16, 32)")
    self.assertEqual(shapes["img_emb_kernel"], "(16, 48)")
    self.assertEqual(shapes["img_pos_emb"], "(16, 16)")
    self.assertEqual(shapes["img_head_kernel"], "(32, 16)")
    # vit_att_ein must be 2D (vit_dim, vit_heads * vit_head_dim) so SbsWriter
    # preserves rows=vit_dim to match TensorInfoRegistry's cols_take_extra_dims.
    self.assertEqual(shapes["vit_att_ein_0"], "(16, 16)")
    self.assertEqual(shapes["vit_qkv1_w_0"], "(16, 16)")
    self.assertEqual(shapes["vit_qkv2_w_1"], "(32, 16)")
    self.assertEqual(shapes["vit_gate_ein_0"], "(2, 32, 16)")
    self.assertEqual(shapes["vit_linear_w_1"], "(16, 32)")
    self.assertIn("vit_pr_att_0", shapes)
    self.assertIn("vit_po_ff_1", shapes)
    self.assertIn("vit_q_norm_0", shapes)
    self.assertIn("vit_key_norm_1", shapes)

  def test_embeddinggemma2_lm_ignores_non_llm_towers(self):
    tmpdir = self.create_tempdir().full_path
    st_path = os.path.join(tmpdir, "model.safetensors")
    sbs_path = os.path.join(tmpdir, "out.sbs")
    csv_path = os.path.join(tmpdir, "meta.csv")
    _write_safetensors(st_path, _make_eg2_tensors(include_distractors=True))

    convert_from_safetensors.export_gemma4_lm_sbs(
        "embeddinggemma2-lm-bf16-pt",
        st_path,
        self._tokenizer,
        csv_path,
        sbs_path,
    )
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


if __name__ == "__main__":
  absltest.main()
