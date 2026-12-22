# HF402 · Reinicio e historia con señal repetida

Experimento sintético propuesto el 22 de diciembre de 2026 UTC sobre
`1c5268fa9f8ada2d944be90dad9b9f450c9b3190`. Sin micrófonos, acceso USB,
reproducción, conversaciones, red ni ejecución doméstica. No se cambia
la supervisión de hardware. Se toman como antecedentes [QD2](QUIET_MEMORY.md),
[QD5](QUIET_TONES.md) y [QD6](QUIET_ONSETS.md). Los datos ya se conocen.

## Qué se intenta separar

En HF395 un capturador con dobles de micrófono, autorización y detección
sin voz dio 75, 75 y 8 cuadros al motor frente a 160 continuos. Los
cuadros 76 y 152 confirmaron una repetición en el primer caso. En el
segundo, desplazar el valor 1 S16 entre dos ceros cambió la huella pero
conservó la energía y la secuencia completa de entrada mel. Es una
prueba de supervisión. No describe el comportamiento del modelo real.

Aquí se ejecutan Silero, el frontal y las dos cabezas ONNX locales
sobre los dos historiales. Verificar los sellos QD5 y QD6, los pesos,
la biblioteca y las voces de QD7 antes de medir. Congelar las posiciones
de retiro, independientemente de cada puntuación. No llamar a estos
retiros simulados recuperaciones observadas ni afirmar que el capturador
actuaría igual al detectar voz o con el turno ocupado.

## Matriz y veto

1. Reproducir 160 cuadros de 1.280 muestras a 16 kHz. Comparar bloque
   repetido y marcador alterno para 1.000, 3.000 y 7.050 Hz y los tres
   controles desplazados +37 Hz de QD6, amplitud entera 64. El desfase
   se reinicia al repetir el bloque desplazado. Añadir las mismas seis
   frecuencias a nivel 22 de QD5, perfil constante y fase cero, con
   dos ceros controlados en las posiciones 0 y 8 del bloque antes de
   agregar el marcador. No afirmar identidad con QD5 al alterar un cero.
   Los dos primeros tonos originales ya produjeron cruces en QD5.
2. En 1.000 Hz para cada amplitud, insertar también cada una de las
   diez locuciones completas de QD7 desde el cuadro de inicio etiquetado
   y conservar su cola. En un ensayo unir el cuadro de inicio justo
   después del cuadro 76 y en otro tras 26 cuadros más. No sustituir ni
   filtrar la voz. Mantener las dos condiciones del marcador. Son
   24 señales sin voz y 80 con voz, de las cuales 40 son controles.
3. Para cada entrada hacer una pasada continua y una interrumpida.
   Sin voz, omitir los cuadros 76 y 152 y reiniciar justo después de
   cada omisión. Con voz omitir sólo el 76. Medir también Silero en la
   última sesión de ocho cuadros aunque todavía no haya cabeza lista.
   No contar un cuadro omitido o en preparación como puntuación cero.
4. Verificar los valores de la fuente y los bytes reales que entran al
   mel, incluido el solapamiento de 480 muestras y el cero con signo.
   Exigir igualdad bit a bit de las dos cabezas entre gemelos de cada
   recorrido. Tras un reinicio se exige igualdad frente al continuo
   desde el cuadro local 26 para la principal y 22 para la secundaria,
   como en QD2. Medir diferencias anteriores y del VAD sin extrapolar
   el horizonte de las cabezas a Silero. Reportar cada discrepancia.
5. Repetir en orden inverso, comprobar contenido y exigir reproducibilidad
   por posición. Conservar ocurrencias sobre 0,40 y 0,90 inclusive por
   cabeza, cruce VAD ≥0,35 y cuadros VAD <0,20. Separar el tramo anterior
   al habla y los primeros 26 cuadros a partir del inicio etiquetado.
   Contrastar qué detecciones se pierden o aparecen al interrumpir el
   historial. No inferir aperturas, cierres, ASR ni acciones de esos
   cruces. Desacuerdo entre repeticiones, medición incompleta o
   diferencias fuera del horizonte impiden usar la conclusión.
