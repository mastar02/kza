# VP2 · Desplazamiento de la señal en el verificador

## Prerregistro

Ensayo exploratorio propuesto sobre KZA `b9afd3e89adcb60cb4b7c83fe75ab2532c29e1e0`.
En los recortes secundarios H90, mover 40 ms de silencio artificial
del comienzo al final podría recuperar verbos en Parakeet y mejorar el
acuerdo con la lectura neutra de Turbo. La referencia de
[`runtime.rs`](../../crates/nexa-audiod/src/runtime.rs#L439-L474)
agrega 320 ms por extremo. [Large](LARGE_PAIR.md) cambió el otro lector.
Aquí se conservan captura, PCM íntegro, duración total, modelos, lectura
de Turbo, consenso, admisión, sala y permisos.

### Material congelado

Usar exclusivamente los tres bancos sintéticos H90 ya analizados.
Excluir el banco ciego. Comprobar los SHA-256 de manifiesto de
`ctc_crops.BANKS`, los WAV contra el manifiesto y las capturas completas
contra la tabla. Contar también las filas sin publicación y conservar el
ordinal original de cada recorte. Validar la correspondencia uno a uno
en orden de manifiesto, incluidos ID, hash del WAV, muestras y límites.

| Banco | WAV | Publicaciones | Tipo 5 | SHA-256 de capture.jsonl |
| --- | ---: | ---: | ---: | --- |
| tune | 348 | 112 | 68 | `49b9702d7084bd8908688fd088d037b21afef77481f846909e758492039bf0c2` |
| guard | 576 | 185 | 88 | `c1717ee4a2ddf7e0d67efee5ab0408104342424a7be25f8e54bde0a734be396e` |
| holdout | 280 | 152 | 46 | `40730cb80a7a65372dcb0d16c74aa9d80d5a4013aeb4acf73c11664589e6fc97` |

### Única comparación candidata

Ejecutar el adaptador Parakeet TDT v3 de producción en CPU, con una
instancia por banco. Registrar versión de ORT, binario y huellas de los
pesos al ejecutar. Para cada uno de los 202 recortes de tipo 5, pegar
las mismas muestras mono de 16 kHz, F32LE, entre ceros. Conservar los
10.240 ceros totales sin tocar silencios ni prefijos originales.
Orden fijo por recorte, 808 lecturas en total.

| Nombre | Izquierda (ms) | Derecha (ms) | Uso |
| --- | ---: | ---: | --- |
| base | 320 | 320 | Referencia |
| candidate | 280 | 360 | Única candidata |
| control | 240 | 400 | Contraprueba de desplazamiento de 80 ms |
| repeat | 320 | 320 | Réplica final |

Sin selección por texto, acuerdo, duración ni resultado. No votar ni
sustituir la candidata por el control. Preservar las lecturas vacías como
tales. El tipo 1 conserva su recorrido original y queda fuera de esta
relectura.

### Evaluación y vetos

1. Antes de interpretar cambios, exigir en cada recorte identidad del
   PCM sin relleno con el que recibió Turbo e igualdad de texto crudo
   entre `base`, `repeat` y el `shadow` original. Informar cualquier
   discrepancia e invalidar la comparación afectada. Rechazar entradas
   alteradas, duplicadas, faltantes o sobrantes.
2. Medir por banco, tipo de pedido y primera publicación por WAV los
   desacuerdos que Turbo ya leyó bien, verbos omitidos o invertidos,
   acuerdos correctos e incorrectos, ganancias y pérdidas pareadas.
   Informar por separado el resultado del control. Incluir en el
   denominador total los pedidos sin publicación. Para cada variante
   informar p50, p95, p99, máximo y cuántas lecturas alcanzan 1.800 ms.
   El tiempo incluye el relleno y la inferencia local. Faltan la espera
   del permiso, las colas y la prueba de silencio de la ruta real.
3. Contrastar las decisiones con el mismo Brain simulado, sin usar el
   texto esperado para decidir. Mantener todos los vetos de evidencia,
   consenso, destino y autorización. Separar admisiones, llamadas,
   respuestas y efectos confirmados. Revisar negativos incluidos en los
   bancos, en especial negaciones, citas, correcciones y sentido inverso.
   No atribuir cobertura a contrastes léxicos ausentes.
4. Para continuar estudiando la candidata exigir algún apagado local
   confirmado adicional en ajuste y en la primera reserva, cero pérdidas
   de aciertos, inversiones, duplicados, efectos indebidos o nuevas
   exposiciones de controles y ningún incumplimiento del presupuesto
   local de 1.800 ms. Un mejor acuerdo aislado no basta. Ningún resultado
   autoriza cambios en producción ni acciones en la casa.

## Interfaz de extracción

En Linux, por banco, con archivos locales fuera de Git y salida nueva.

```sh
NEXA_LAB_BANK="$BANK" NEXA_LAB_MODELS="$MODELS" \
NEXA_LAB_CAPTURE="$CAPTURE" NEXA_LAB_ASR="$OUT" ORT_DYLIB_PATH="$ORT" \
cargo test --locked --offline -p nexa-audiod --features hardware,voice-lab \
  --test voice_lab synthetic_verifier_phase -- --ignored --exact
```

Una línea JSON por recorte tipo 5 en el orden original. Claves `id`,
`clip` (ordinal desde cero), `sha256` (WAV), `start`, `end` (intervalo
semiabierto en muestras), `pcm_f32le_sha256` (recorte sin ceros añadidos)
y `reads`. Cada elemento de `reads` tiene `name`, `left_ms`, `right_ms`,
`text` (salida cruda del adaptador) y `latency_ms` (milisegundos de reloj
monótono con fracción). La extracción no ejecuta Brain. El análisis
posterior debe comprobar también la integridad del JSONL completo.
