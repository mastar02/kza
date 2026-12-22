# AR413 · Disponibilidad temporal de dos testigos sin activación

Ensayo sintético propuesto el 22 de diciembre de 2026 UTC. Prolonga
[AR380](ARRAY_METER.md) en una selección conocida de AR369. Reloj
monotónico real, audio de prueba y cuatro instancias de RoomPipeline
con Silero y OpenWakeWord locales en CPU. Sólo para voice-lab. Sin USB,
red externa, servicios de producción, transcripción ni acciones. La marca
de fin es anterior al arbitraje. No acredita entrega o autorización.

## Selección previa

Plan de AR369 en su primera ejecución y huellas de las entradas históricas.

| Objeto | SHA-256 |
| --- | --- |
| Plan | `6db8839a263cb5129d4a22030b079242b22ec763f285c2ddbfea46d812d07819` |
| Trayectorias del detector | `879554db199fe591253acec54ed2298336bc0fc943f9f53fd525cb2c39a70b5d` |
| Publicaciones | `b5d9cff5ebac25b13f31ba36a4a5403e3c30be0325c5a91fd280b55a5d5e8cca` |

Usar las posiciones pares 8, 10, 12, 200, 472, 474, 476, 912, 936, 938,
940 y 1216, con índice desde cero. Nueve son tres voces de apagado local
en las mezclas clear, gain e impact. Las posiciones 936, 938 y 940 son la
misma voz. Sólo detectó la cocina y en la casa simulada se eligió una sala
equivocada. Incluir tres controles de los cuales dos tuvieron publicación.
No usar el orden forzado de llegada de AR369 ni atribuir cambios al
observador sin comparar con la misma temporización.

## Relojes y contrastes

- Repetir cada posición dos veces en orden inverso. En cada orden,
  ensayar demoras 0, 40, 240, 640 y 800 ms, también invertidas. Inyectar
  la demora una sola vez, justo al entrar a inferencia del VAD en el cuadro
  de índice 47 de la sala de origen (escritorio). Los otros productores y
  el productor de esa sala siguen entregando cuadros cada 80 ms desde un
  inicio común, sin esperar a la inferencia. Registrar tiempos efectivos.
  Usar un comparador sin observación con la misma cadencia en el caso
  sin demora en cada una de las 12 entradas por orden, alternando cuál va
  primero. Son 120 recorridos observados y 24 de control. Mantener el
  árbitro normal, contexto previo habilitado, sin seguimiento y sin lector
  secundario. No pausar Tokio ni simular marcas del reloj.
- Rechazar datos parciales. Exigir el número exacto de cuadros por rol,
  secuencias desde uno sin saltos, época constante, sin reproducción,
  llegada original presente y no posterior al procesamiento. Verificar
  RMS de la mezcla y cada probabilidad binaria de VAD y activación frente
  a AR369, también si no hay publicación. Conservar demoras, huecos
  y resultados de arbitraje por separado. No borrar una divergencia
  válida por haber obtenido un resultado diferente en el otro orden.
- Medir el testigo de AR380 sobre las cuatro señales, sin influir en el
  árbitro ni demorar su publicación. Para cada primer cruce W, examinar
  el resultado a W+3 por orden de secuencia. Una objeción doble requiere
  máscara 7. Comparar la última observación necesaria con el instante
  del cierre que precede a la resolución de la misma sala. Exigir margen
  positivo estricto. La comparación retrospectiva sólo da una cota de
  disponibilidad de los datos, no mide el coste del transporte real o
  una decisión implementada. La alineación por cuadro sólo se conoce en
  el sintetizador. Marcar aparte la falta de apoyo temporal ante más de
  40 ms entre las llegadas de un mismo cuadro de las cuatro salas desde
  el inicio hasta W+3. No usar ese resultado como soporte físico.
- Vetar el uso del indicador ante cualquier pérdida de la objeción en las
  tres mezclas críticas, nueva objeción a origen correcto, discrepancia
  de señal, cierre o soporte ausente, llegada tardía, o cambio de sala,
  seguridad, número o intervalo de publicaciones respecto al comparador
  sin demora. Separar las diferencias con AR369, las de la propia pareja
  a ritmo real y las de estrés. No extrapolar estas pruebas a sincronía
  entre dispositivos físicos ni convertir una objeción en destino.
