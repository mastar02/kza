# QD7 · Captura de una orden después de un cruce débil

## Prerregistro del 16 de diciembre de 2026

Experimento sintético de laboratorio sobre `6ddc154aec298e6b6dd8ed1b1edae6d2bb529a5c`.
QD6 encontró 79 primeros cruces nuevos sobre 132 transiciones de tonos
seleccionados, ninguno en vecinos ni con el desplazamiento de 37 Hz.
Mediremos si la **misma voz posterior** pierde cobertura en RoomPipeline
cuando la precede un tono con un cruce primario bajo. No se fuerza un
disparo, ni se altera la máquina de captura o sus umbrales. No hay audio
personal, dispositivos, interpretación de órdenes ni acciones.

## Selección anterior a la captura

Revalidar QD5 y QD6 con sus generadores y los SHA256 del informe completo.

- QD5 `674717ecf7ff4678811a6d40f96467c3603af36a7df882f4350f7dd1f351b01e`.
- QD6 `21b24f7a1d2a79b1ec030c548736695d5b739eb77eaccf1a6e86b40293ec7f61`.

Tomar el primer `seen` en orden QD6 con `witness` y `new_low26` en cada
estrato, sin ordenar por score, energía o instante. Los cuatro estratos,
en orden, son 1000 Hz estable sobre blanco, 3000 estable sobre red, 7050
modulado sobre blanco y 7050 modulado sobre red. El primer alto debe ser
un flanco posterior a los 64 cuadros de fondo con al menos 32 cuadros
previos por debajo del umbral. Si falla alguna comprobación, no sustituirlo.

Seleccionar sólo por identificador y etiqueta en los bancos sintéticos
`tune` y `guard` ya fijados por `bridge_proof_inputs.bank`. Sin consultar
ninguna salida de captura o ASR de las fuentes. No abrir otras reservas.

| Fuente | Papel |
| --- | --- |
| tune-0-001-0 | apagado local cercano |
| tune-1-000-1 | encendido local lejano |
| tune-2-007-0 | apagado de escritorio cercano |
| tune-0-005-1 | encendido de escritorio lejano |
| tune-1-012-0 | hora |
| guard-0-000-0 | negación |
| guard-1-009-2 | cita con pausa |
| guard-2-016-0 | cancelación al final |
| guard-0-025-1 | nombre competidor |
| guard-1-042-0 | apagado sin invocación |

## Geometría y contrafactuales

Sea p el índice **desde cero** del primer alto de la primaria en el
testigo QD6 (restar uno a `first`). Tres brazos por celda, en orden.

- `tone` conserva la señal QD6 hasta el cuadro p inclusive.
- `shift` conserva hasta p la transición QD6 equivalente con +37 Hz,
  misma historia, fase, perfil y borde.
- `floor` conserva hasta p únicamente el mismo fondo QF1.

Exigir que ninguno de los controles tenga un cruce hasta p inclusive.
A partir de la muestra (p + 1) × 1280 los tres brazos tienen exactamente
los mismos bytes. El tono cesa tras p. Continuar el fondo a su fase original
hasta incorporar el archivo fuente. No añadir un segundo tono ni un score.
La distancia al cuadro que contiene la primera muestra de habla anotada
es d, en orden 28, 31, 32, 35 y 48. La fuente tiene 30 cuadros iniciales
completos de ambiente y la fase original del habla dentro del siguiente.
La traslación en cuadros es `p + d − 30`. Cuando d vale 28, quitar sólo los
tres cuadros iniciales de ambiente para no tocar p. En los demás casos
conservar íntegro el WAV fuente. No usar el perfil de solapamiento.
Mantener cada muestra desde el inicio anotado hasta el fin exclusivo y toda
la cola original. No normalizar, superponer, filtrar o volver a sintetizar.

Por testigo incluir primero un trío sin frase, con 96 cuadros de fondo tras p,
y luego los diez estímulos en el orden anterior con sus cinco distancias.
Son 612 WAV S16LE mono de 16 kHz. Las 204 celdas son contrastes pareados.
Contar por separado huellas distintas. El mismo contrafactual de fondo puede
reaparecer. No interpretar los 612 recorridos como ensayos independientes.

## Controles de identidad y criterio

Compilar las mismas dos pruebas nativas de QD3, con sólo la primaria.
Validar la grilla, muestras, marcas, huellas y orden de ambos JSONL contra
WAV regenerados, el umbral f32 de 0,40, todos los contadores y clips por QD3.
Exigir identidad binaria de RMS con el PCM y de VAD y score primario con
QD6 hasta p. Desde p + 26 inclusive los puntajes primarios de los tres
brazos deben coincidir por la historia idéntica. No exigir convergencia a
Silero ni a la máquina de estado. Una divergencia de estas comprobaciones
invalida el contraste. Registrar altos previos al habla también en los
controles tras interrumpir el tono y distinguir tríos sin esos cruces.

La métrica principal en pedidos es la **primera** publicación que abre la
lista, si cubre el intervalo anotado entero, tiene cola `quiet` y no marca
recorte inicial. Registrar por separado la cobertura geométrica de la primera
y de cualquiera, ausencias, inicios tardíos, finales anticipados, cortes,
varias entregas y contadores nativos. Comparar `tone` con cada control
y con ambos simultáneamente. Una pérdida frente a ambos en el mismo pedido
requiere investigación aunque se compense con una ganancia en otra celda.
En controles, una nueva publicación es exposición de audio a la etapa
siguiente. No implica que se haya permitido o ejecutado una acción.

Desglosar por fuente y distancia, también por testigo. El primer cuadro
tras p con VAD ≥ 0,50 y RMS ≥ 0,006 es sólo un segundo reloj diagnóstico.
Como en LP4, su desfase respecto del inicio anotado puede mover la voz
a otra ventana del endpoint. Contar los recortes por ambos relojes sin
volver a elegir posición. Un final anticipado puede ocultar una cancelación.
El simulador da contadores agregados por onda. No adjudicar cada NoSpeech
a un índice por inferencia. Esta comparación mide la intervención acústica
completa, incluido el borde de salida y cualquier memoria de VAD o ruido.
No prueba por sí sola una causa interna ni justifica un cambio de producción.
