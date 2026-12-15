# Persistencia de la ventaja acústica entre salas

## Prerregistro del contraste de ajuste

**Estado** `proposed` · 15 de diciembre de 2026. Solo laboratorio sintético.
El contraste anterior ya se observó. Con su margen aún quedaron dos
elecciones equivocadas claras en el brazo con P12 en el escritorio, el
mismo impacto en dos órdenes de entrega. Conocemos esa limitación. Se
congela una sola regla antes de obtener niveles por cuadro. El resultado
sirve para rechazarla o pasar a una prueba independiente.

### Entradas y comparador

- Referencia `rc29wit4/run.json` con SHA-256
  `f514687079480da87ba14f3c87101f7a6aa0afd528173d5ad0c583981048d247`.
  Usar exclusivamente el ajuste completo de [ARRAY_WITNESS.md](ARRAY_WITNESS.md)
  y sus dos referencias fijadas. Hay 51 entradas, ocho perfiles, cuatro
  rotaciones y dos órdenes, 3264 filas por brazo. Las rotaciones y órdenes
  no son ejemplos independientes. Las competiciones P12 son simuladas.
- El archivo conserva la mejor terna por sala, insuficiente para demostrar
  persistencia. Regenerar las mediciones con el mismo corredor. Obtener
  de Rust los valores ya calculados por cuadro en el observador, sin
  alterar su estimación de piso, la inferencia ni la elección. Rechazar
  diferencias de plan, mezclas, modelos, trazas, resultados, publicaciones,
  intervalos, ternas y resumen previo. Solo se admite distinto orden de
  mensajes concurrentes.
- Para cada publicación excluir el último cuadro como antes. Trabajar
  en el intervalo común semiabierto `[start, limit)`. La fuerza es cero
  si VAD < 0,50 o RMS < 1,8 veces el piso anterior. Si supera ambos
  requisitos, usar RMS dividido por 1,8 veces ese piso. Conservar los
  valores binarios originales, sin mapear ausencias a ceros.

### Única hipótesis

1. Aplicar solo a una publicación única que era clara y conservó margen
   en el contraste previo. Permanecen cerradas todas las dudas previas,
   las contradicciones y los empates. No modificar ganador, grabación,
   oportunidad, permisos ni criterios de publicación. No usar el origen
   esperado, el perfil, el generador, el orden ni la posición del impacto.
2. Exigir las cuatro series completas. Un canal sin cuadros o con señal
   inutilizable invalida la evidencia. Comprobar desde el principio de la
   historia del piso hasta `limit` exclusivo si hay un bloque entero de
   ceros, constante, totalmente en los raíles, fuera de rango, no finito
   o repetido exactamente. No confundir VAD bajo con ausencia de canal.
   Este control acotado no prueba que el dispositivo físico esté sano.
3. En cada índice con fuerza positiva del ganador, tomar el máximo de los
   otros tres canales sobre el entorno de ±2 cuadros, limitado al intervalo
   común. El radio es el del comparador anterior, sin conocer el retardo
   del perfil. El índice aporta un voto si el cuadrado de la fuerza propia
   supera estrictamente el doble del cuadrado de ese máximo. Cada índice
   vale una vez, independientemente de su nivel.
4. Conservar claridad solo con tres votos distintos o más, separados el
   primero y el último por al menos tres índices. Se mantienen los 240 ms
   de evidencia positiva del contraste anterior y se exige que una sola
   terna de 80 ms por cuadro no baste. Un golpe de dos cuadros más uno
   de voz contiguo tampoco basta. No hace falta que los votos sean
   contiguos. El único cambio posible es elevar la ambigüedad.

### Criterios y coste

Informar por brazo y por perfil las transiciones pareadas desde el estado
original y desde el margen. Separar los perfiles con origen definido,
empate, pérdida y silencio, además de los dos órdenes. Contar ausencias,
duplicados y vetos. Medir en Python el tiempo de CPU y de pared del
criterio adicional por elección evaluada, el número de índices activos
y comparaciones. Excluir regeneración, validación y serialización. No
extrapolar esos tiempos al servicio.

Para pasar a validación independiente se exigen simultáneamente en cada
brazo cero elecciones incorrectas claras con origen definido y al menos
98 % de las elecciones correctas claras originales conservadas, con
denominador positivo, sin redondear. Informar también retención frente al
margen. Exigir cero publicaciones múltiples o en silencio y cero elecciones
claras en empate o al perder el origen. No se admite promoción ni se mide
ninguna acción doméstica. Las etiquetas solo se usan al puntuar.
