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
