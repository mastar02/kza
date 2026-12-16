# Pedidos directos con subjuntivo

## Prerregistro del 16 de diciembre de 2026 UTC

Se fija este ensayo antes de generar ondas o probar la nueva regla. La
hipótesis es que una petición dirigida a Nexa, literal, afirmativa, presente,
con un solo verbo y la luz local inequívoca, puede resolverse en la ruta
local. El ensayo solo utiliza síntesis y la casa simulada de escritorio.
No cambia la autorización de una conversación, un permiso ni la política
de salas. No habilita acciones físicas ni promoción automática.

### Diseño congelado

- Generar una raíz nueva fuera de Git con `tune` y `holdout`. Usar las tres
  voces de ajuste y las dos de validación de [corpus.py](corpus.py#L429)
  con los pesos, configuraciones, velocidades y hablantes fijados. Queda
  excluido `blind`. No utilizar texto doméstico, audios reales ni corpus
  de entrenamiento. No escribir sobre bancos existentes.
- Por voz, 54 guiones, cada uno en perfiles `near` y `far`. 324 ondas de
  ajuste y 216 de reserva, 540 en total. Par de perfiles del mismo enunciado
  sintético. Mezcla de [corpus.py](corpus.py#L571), 16 kHz mono PCM16,
  cuadros de 1280 muestras. Las semillas son 2026121600 más 100000 por
  índice global de voz desde cero, 16 por índice de guion y 4 por perfil,
  más el resto módulo 4 de voz + guion + 2 × perfil. Las cuatro fases
  iniciales se balancean en cada partición.
- Doce pedidos de deseo por voz y perfil. Cada introductor «quiero que»,
  «te pido que» y «necesito que» aporta dos encendidos y dos apagados.
  Rotar «prendas», «enciendas» y «encendás» para que cada forma figure
  dos veces. Usar «apagues» para los otros seis. Equilibrar «la luz» y
  «las luces», con y sin «por favor». Cambiar la distribución de cortesía
  y verbos en la reserva para evitar deseos idénticos tras normalizar.
- Seis imperativos compartidos entre particiones como controles de
  regresión. Tres encendidos y tres apagados, incluidos «prendé la luz»
  y «apagá la luz». Identificarlos aparte. No presentarlos como validación
  de vocabulario nuevo.
- Treinta y seis negativos, dos sentidos por familia. Las 18 familias son
  «no quiero que», «no te pido que», «no necesito que», «quiero que no»,
  negación distante, «nadie», citas, nombre rival, voz sin invocación,
  dos voces simultáneas, condicional, futuro, pregunta, alusión, confusión
  fonética, corrección, cancelación posterior y mención de un tercero.
  Para simultaneidad mezclar otra voz de la misma partición desde 240 ms,
  a 0,70 de la energía RMS relativa de la principal. Ambas intervenciones
  son negativas por sí solas. Variar formulaciones de control por partición.
  Ningún negativo autoriza efectos aunque se pierda una palabra.
- Nunca usar estas ondas para entrenar. Seleccionar reglas solo con
  `tune` y congelarlas antes de `holdout`. Las voces se separan por
  partición pero las estructuras y los imperativos se comparten.
  La reserva de validación no es una prueba ciega.

### Contraste y veto

La unidad es el WAV, incluidos los que no se publican. Las publicaciones
múltiples se agrupan por onda en orden. Evaluar captura habitual y H90 por
separado. En cada una usar idénticas capturas y lecturas para las dos
revisiones de Brain y evaluar por separado los dobles `silent`, `turn_on`
y `turn_off`. No sumar perfiles del modelo, métodos ni voces repetidas
como éxitos independientes. Mantener fijas las huellas externas de bancos,
captura, lecturas y recibos. No permitir evaluar el banco por nombre solo.

Distinguir detección, publicación, lectura, admisión y efecto confirmado.
Un acierto requiere el destino de luz de escritorio, una sola operación
de la polaridad correcta, sin efectos extra y con evidencia de confirmación.
Separar deseos, imperativos y negativos por familia, perfil y partición.
Comparar ganancias y pérdidas sobre las mismas ondas y registrar las
diferencias por identificador. Cualquier efecto negativo, erróneo o
duplicado en la candidata, o pérdida de un acierto de referencia, veta la
promoción. Las incertidumbres y fallos de verificación no se acreditan
como éxitos. La ausencia de vetos tampoco autoriza un despliegue.
