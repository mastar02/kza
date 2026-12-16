# PC4-C · Identidad exacta de los tres adaptadores

**16 de diciembre de 2026.** La comprobación previa de la [enmienda de
caché](AMBIENT_CONTRAST_CACHE.md) se bloqueó al validar la clave, antes
de comparar puntuaciones. Había cambiado también el tercer adaptador.
El diff de `wake_bank.rs` añade la delegación de `review_crossing` a
`self.primary`. Esta inspección identifica el cambio de procedencia.
La equivalencia de resultados todavía debe probarse por separado.

Esta enmienda reemplaza exclusivamente el punto sobre los adaptadores.
Exigir dos listas exactas y ordenadas, calculadas mediante `git show` y
`shasum -a 256` de cada blob en las dos revisiones. El orden viene de
`crates/nexa-audiod/tests/voice_lab/inference_cache.rs`, líneas 216 a 220
de la revisión de PC4. Los nombres son relativos a `crates/nexa-audiod/src`.

| Adaptador | PC3 · 9b87b778637061dc5c78e715b51149755741eb15 | PC4 · 7202b03c9aab8fa8463bd5c2fd238a9a90c073e2 |
| --- | --- | --- |
| `hw/onnx/mod.rs` | `a2737f3e74ccdc50e12c4a61a3991f0c65490fb2f978baaabeb928955598deec` | `afc5f38d54953563480b7c60974899b927ddcff44af12852246aa5162da0f59b` |
| `hw/onnx/wake.rs` | `ffa6f763da5f63ad0b01094123ce37a246d31307b3827d2a2badb5a21aa1f756` | `4ba887bd17766933f4632095a096314ed5e370ef6797ab22fa4520d2485050d1` |
| `wake_bank.rs` | `4c3ec578fbd1bbbccdf49fc24dc1460d292d98b761adc2d268868a029ba25515` | `e17243b72b062ba564ba1d5b1e054c3d16241ce1c4386a9d6d7c28c6b80812dd` |

La nueva huella fija de `rc44pc4cache1/scores.json` es
`8d3c6d722fb28a0cbff61ab7c48af5078a4dff10f26a8e16cc813a24dc4d89bb`.
Mantener el sello histórico y la verificación del resto de la clave,
los WAV, el PCM, las puntuaciones bit por bit y ambos relojes por separado.
Rechazar cambios o permutaciones de estas huellas aun con modelos iguales.

Para el indicador auxiliar de veto se conserva la regla de PC3 en
`rearm_proof_witness.ordinary`. La primaria usa 0,40 y el banco de
velocidades usa 0,55, ambos en f32. El primer cuadro P12 se incluye en
el veto porque los cruces simultáneos lo bloquean. Ver `runtime.rs`,
líneas 2435 a 2453, y `runtime/lab_probe.rs`, líneas 74 a 94. En el
primer código de PC4-C se había aplicado 0,40 también al banco. Se corrige
antes de la primera medición completa, sin cambiar los umbrales de cruce
de la primaria ni de P12, ni modificar la prueba PC3.
