# Evidencia CTC de frase completa frente a lecturas rivales

## Protocolo anterior a la medición

Pregunta exploratoria. ¿Una lectura espontánea de encendido o apagado
resiste mejor los controles si se contrasta **la frase entera** con
nombres próximos, polaridad opuesta y negaciones? [INITIAL_CTC](INITIAL_CTC.md)
y [CTC_CROPS](CTC_CROPS.md) estudian el inicio. [VERB_CTC](VERB_CTC.md)
busca patrones internos. [OFF_CONTRAST](OFF_CONTRAST.md) distingue
comienzos de apagado. Una corrección final puede compartir ese comienzo.

Esta prueba offline únicamente puede **vetar** una propuesta observada.
No repara un nombre, verbo u objeto, no reordena transcripciones, no
decide una intención y no autoriza acciones. Un veto no puede aumentar la
sensibilidad de la base a la que se aplica. Se mide su coste junto con
la reducción de exposiciones. No se prueba habla privada ni producción.

### Inventario y orden fijos

- Trabajar con los cuatro archivos de `phase_repeat_inputs.PINS` sobre
  los mismos WAV y recortes de H90. Validar las 112, 185 y 152 filas de
  ajuste, guarda y primera reserva. Medir exclusivamente la primera
  publicación de cada señal. Contar las demás aparte y mantener las no
  entregas en las métricas de extremo a extremo de reconocimiento.
  Agregar los 528 controles `plain` de nombres y contexto. Excluir el ciego.
- Medir ajuste, cerrar sus huellas y la receta antes de abrir guarda,
  primera reserva y controles, en ese orden. No ajustar parámetros ni
  elegir variantes a partir de los aciertos. Los bancos ya se utilizaron
  en otros ensayos. No constituyen una validación independiente.
- Usar solo las transcripciones neutrales originales `reads[0]` de
  Turbo y el texto Parakeet de la misma publicación. Comparar por
  separado cada fuente y el subconjunto con acuerdo no vacío según
  `third_vote_report.words`. Turbo es el análisis principal. Ninguna
  lectura sustituye a otra. Los controles externos solo tienen Turbo.
- Sin recortes nuevos, relleno ni remuestreo. Verificar las huellas de
  manifiestos, entradas, PCM mono S16 y float32 a 16 kHz y lecturas.
  Una sesión de Wav2Vec2 español de letras con `initial_ctc.PINS["char"]`,
  CPU de dos hilos, misma normalización por recorte y 41 logits.
  Reutilizar una matriz por PCM idéntico dentro de cada banco. Conservar
  únicamente las matrices sintéticas y los resultados fuera de Git.
  Registrar tiempos de inferencia, cálculo CTC, CPU y memoria de proceso.
  Verificar después las decisiones desde logits por SHA-256 sin inferencia.

### Candidatos, controles y comparaciones

1. Medir nombre inicial por ruta libre greedy y por probabilidad acumulada
   de prefijo ≥ 0,00001, el diagnóstico anterior de letras. Usar
   `initial_ctc.Prefix`. Medir también nombre y texto exacto de cada
   lectura con `measure.words`. La ruta greedy nunca propone una acción.
2. Solo contrastar lecturas completas que ya empiezan por «Nexa», con un
   único verbo directo de prender, encender o apagar y alguna palabra
   después del verbo. Admitir «por favor» o «porfa» antes. No seleccionar
   el objeto por lista ni añadir dispositivos. Admitir `prende`,
   `prendeme`, `encende`, `encendeme`, `enciende`, `apaga` y `apagame`
   tras plegar tildes. Abstenerse ante preguntas, comillas, caracteres
   sin representación, más de 96 caracteres normalizados, indicios de
   cita, negación, corrección, conjunción o segunda orden. Si la otra
   lectura observada contradice explícitamente la polaridad o contiene
   negación, corrección o cita, abstenerse también. Conservar motivo y
   cobertura antes de los filtros. El contraste solo recibe texto y
   evidencia acústica, nunca etiquetas, tipo de pedido o nombre del banco.
3. La hipótesis positiva es la secuencia completa observada. Solo para
   calcular masa acústica, aceptar las grafías del nombre de
   `initial_ctc.Prefix` y vocales con o sin tilde. Mantener la ñ. Sumar
   caminos completos mediante CTC en logaritmos con todos los símbolos
   del softmax. Colapsar repeticiones por ID original antes de quitar
   blancos y plegar tildes. Permitir separadores al inicio y al final y
   uno o más entre palabras. No permitir reinicios tras habla inicial
   ni continuación arbitraria después del objeto.
4. Conservar el resto literal y enfrentar el nombre a su omisión y a los
   nueve rivales de `name_controls.NAMES`. Incluir cambios al verbo opuesto,
   omisión de verbo, «pagá», «a pagar», «apagar» y «apagada» ante apagados.
   Contrastar «no» antes del nombre, antes del verbo y al final, formas
   negativas de subjuntivo, «nunca», correcciones finales y prefijos de
   cita. Incluir la otra lectura completa y el texto greedy completo si
   son representables. Una cadena normalizada se suma solo una vez.
   Las variantes sirven únicamente como evidencia contraria. No
   renormalizar entre opciones ni convertir la razón en confianza.
5. Comparar la propuesta textual sin CTC, con nombre greedy, con prefijo
   acumulado y con dos vetos encadenados sobre este último. Primero
   exigir masa de frase completa ≥ 0,00001. Luego exigir que esa masa
   supere estrictamente cuatro veces la suma de los rivales. Si la
   lectura greedy contiene símbolos no representables o indicios de
   negación, cita o corrección, abstenerse en el contraste final. Separar
   el efecto de masa, rivales y estos vetos. Informar masa fuera del
   conjunto, diferencia de logaritmos y clase rival dominante.
6. Hacer visible la pérdida de contexto de captura por separado. Una
   marca de inicio cortado o de competencia impide cualquier conclusión
   de integridad, aun cuando la evidencia textual sobreviva. Nunca usar
   el tipo de control para decidir. En los gemelos con contexto eliminado
   exigir decisiones idénticas a igualdad de PCM y lecturas.

### Métricas y criterio de descarte

El objetivo es una referencia de iluminación `on`, `room_on`, `off` o
`room_off`. Registrar propuestas conservadas, texto exacto, polaridad,
inversiones y omisiones, por fuente, dirección y tipo. Desglosar cada
banco por señal y por primer recorte, disparo, corte previo, y distinguir
controles con nombre, sin nombre, rivales, negaciones, citas y contexto
dañado o eliminado. Separar otras solicitudes de los negativos.
No atribuir transcripción completa a un control mutilado. Mantener los
12 controles intactos de nombre correcto como comprobación positiva de
nombre, sin autoridad de acción. No agregar sus réplicas de sufijo a
las 252 referencias negativas intactas.

Para justificar otra evaluación, exigir en Turbo, frente al prefijo
acumulado, conservación de todos los pedidos objetivo exactos y de
polaridad correcta en **ambos** bancos de pedidos, con al menos un
acierto completo de cada dirección en cada banco. Exigir cero inversiones,
cero exposiciones nuevas y reducción estricta de propuestas en guarda y
en negativos intactos de nombres y contexto. Al menos uno de esos
bloqueos debe proceder realmente del margen de rivales después del suelo
de masa y sin veto léxico greedy. Si no hay oportunidades, no se atribuye
una mejora. Informar también todas las pérdidas frente al texto inicial,
exposiciones residuales y resultados de Parakeet y acuerdo, sin cambiar
de análisis principal. Ningún resultado autoriza promoción.

## Ejecución reproducible

El protocolo anterior quedó en `3967e17508c62bb78742d78117ef296f03b16f69`.
Usar en Linux el checkout limpio del lector y el entorno del laboratorio
con ONNX Runtime y los metadatos de paquetes de [PHASE_REPEAT](PHASE_REPEAT.md).
El cargador valida los pesos `$L/assets/char/model_int8.onnx` y
`$L/assets/char/vocab.json` y exige el proveedor CPU. No carga Whisper
ni Parakeet. Definir `L` como la raíz externa del laboratorio sintético
y `OUT` como un directorio nuevo fuera de los insumos y de Git.

```bash
set -euo pipefail
umask 077
S=tests-v2/voice_lab
ARGS=(
  --assets "$L/assets"
  --tune "$L/tune" "$L/h90-native-tune/run.json"
  01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c
  --guard "$L/guard" "$L/h90-native-guard/run.json"
  6b5e44be361a52c330707f33fcb55324a970bd8f8eec889715f8d4626a537bf7
  --holdout "$L/holdout" "$L/h90-native-holdout/run.json"
  f513f5973a49a53df23c7b532a327d426ce553ed8db82ef7074dd68b43a519dc
  --controls "$L/ctc-controls" "$L/rc24cn-plain/run.json"
  86322556d02f3aa3192a16180c94d884c42e3c66dd51be52ad6f528c837c3a62
)
CUDA_VISIBLE_DEVICES='' python -B "$S/rival_ctc.py" "$OUT" "${ARGS[@]}"
```

Conservar el SHA-256 de `run.json` impreso junto a `complete`. Para la
verificación en otro proceso, asignar ese valor registrado a `PIN`. No
recalcularlo desde el archivo bajo inspección. Mantener la misma revisión,
las entradas y versiones. La verificación no crea una sesión ONNX.

```bash
CUDA_VISIBLE_DEVICES='' python -B "$S/rival_ctc.py" "$OUT" \
  --verify "$PIN" "${ARGS[@]}"
```

Se conserva `freeze.json` con las huellas del protocolo y del informe de
ajuste, ligadas también a los tres conjuntos posteriores. Cada archivo
`.f32le` concatena en orden de primera aparición los logits sintéticos de
cada PCM distinto. Hay 41 valores float32 por trama y la cantidad de
tramas se obtiene con `initial_ctc.steps` sobre las muestras de entrada.
El JSONL identifica la matriz por SHA-256, conserva las lecturas y registra
el motivo de abstención. Los tiempos de inferencia son nulos cuando
`reused` indica reutilización. El verificador recalcula prefijo, caminos
completos, alternativas, vetos y métricas. No vuelve a medir tiempos ni
acredita por sí mismo el origen de logits sin la huella externa de la
corrida.

### Interpretación

- En `run.json`, cada banco de `splits` informa `archived`, `measured`,
  `later_clips` e `inferences`. Las primeras publicaciones y las
  inferencias efectivas pueden ser menores que el inventario original.
- En `groups`, consultar `targets`, `target_on`, `target_off`,
  `context_uncertain`, `quote`, `negation`, `intact_negative` y `damaged`
  cuando correspondan. Los grupos se solapan. Los de contexto de captura
  y tipo de disparo solo tienen denominador de recortes entregados.
  `turbo_rates` separa tasas sobre el total y sobre lo entregado. Los
  intervalos de Wilson son descriptivos. Las señales comparten voces.
- Cada fuente informa la lectura original en `raw`, los descartes previos
  en `blocked_text` y las propuestas conservadas en `views`. `text` es
  la base tras los controles léxicos comunes. `greedy` y `prefix` aplican
  los dos detectores de nombre por separado. Sobre `prefix` se encadenan
  `mass`, `rivals` y `final`. `kept` cuenta supervivientes. Interpretar
  `exact` solo con referencia textual e `inverted` y `right_direction`
  solo en los pedidos objetivo. Ninguno cuenta acciones reales.
- `decisive_rivals` agrupa por rival dominante los casos rechazados
  por el margen que no iban a ser vetados por el texto greedy.
  `eligibility` indica si se justifica otra prueba. Los logaritmos
  nulos indican masa imposible o diferencia no finita. Las cadenas
  acústicas plegadas no sustituyen a las lecturas de origen.
