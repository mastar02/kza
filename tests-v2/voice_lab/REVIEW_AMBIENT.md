# RW7 · Cancelaciones de revisión al guardar conversación

**Propuesta de laboratorio, sin habilitación.** Base `c1f181c2`. Se conserva el
pase en CPU y sus cuatro hilos. La prueba distingue un aviso al guardar de la
actividad de una petición en vivo. No intenta reconocer voz ni medir latencias
domésticas. Sólo usa las entradas numéricas de [RW3](REVIEW_SERVICE_CURVE.md)
y dobles en un directorio efímero. Sin dispositivos, red, HA, micrófonos,
pesos, archivos de audio ni registros de usuarios.

## Cadena que se contrasta

* En `pipeline/turns.rs:602–630,691–696,802–883` el ingreso ambiental tiene su
  propia cola. Sólo la rama de otras clases llama a `review.activity()`.
  La lectura inicial del ambiente y la tercera lectura de revisión usan
  puestos distintos en `workers/nexa-ml/src/nexa_ml/server.py:295–305`.
  Verificar que comprobar la fuente y hacer la lectura ambiental con un
  doble no altera el reloj ni interrumpe una comparación en marcha.
  El ensayo comienza tras autorizar la revisión. No reproduce clasificación
  de medios, identificación de sala ni entrega previa desde audiod.
* A usa `Review::store` y el consumidor de `review/mod.rs:537–569,912–1026`
  vigentes. B cambia un único aviso en una tarea de prueba. Sólo para una
  `Conversation` guardada durante una comparación CPU activa, sin retirar
  ninguna fila y con los plazos de la bóveda aún por encima del presupuesto
  completo de esa RPC antes y después, usar el aviso de espera de RW3.
  Comprobar también vigencia de la ventana, borrados temporales y etiquetas
  al inicio. No consumir ni limpiar avisos concurrentes de `change`.
  La hora de última actividad se actualiza igual, aun en B. Al terminar la
  RPC se vuelven a comprobar los permisos y los vencimientos habituales.
* Todo otro trabajo o evento mantiene la ruta vigente. No adelantar la
  atención de la cola. Conservar cinco segundos desde la última actividad,
  un segundo entre inicios, cuotas, prioridades, reintentos y presupuestos.
  No aplicar RW5. Ningún selector en producción, configuración o entorno.

## Controles previos a la curva

Iniciar una orden directa de RW3 en el segundo cero. Durante su primera
comparación (8 s, coste 4.300 ms), comprobar la fuente y la lectura ambiental
desde 8,5 s y guardar al segundo 9. Esperar cancelación en A y final normal
en B. Repetir con actividad en vivo concurrente, pausa, borrado, expulsión
por espacio y vencimiento al insertar. Deben prevalecer en ambos brazos.
Aislar además el rechazo de una inserción tras un salto del reloj civil que
purga la fila. El código de base notifica sólo si guardó. Reportar el
resultado observado por separado y exigir que no se reincorpore una fila
eliminada. Una falta de interrupción en esa prueba impide recomendar B.

## Carga y contabilidad

* Usar Tokio en pausa y `run_command_review` con sesión, cola y bóveda
  reales. Cada par tiene 24 llegadas idénticas y cuatro salas. Repetir
  las tres formas y periodos de RW3 (regular, tríos simultáneos y ráfagas,
  6, 10 y 20 segundos). Añadir conversaciones solas, una cada 9 s o cuatro
  simultáneas cada 9 s, rotando salas. Costes fijos en ms de 215 para
  rellenos y segunda lectura, 290 o 400 para señal y 4.300 o 5.000 para
  revisión CPU. Total de 44 pares. Alternar A/B y B/A y comprobar identidad
  de cronologías. La llamada CPU cancelada ocupa su puesto hasta el fin
  previsto. Cierre a 24 periodos (6 para los cuartetos) y 600 s adicionales
  para drenar. Tratar como error una cola inconclusa tras el drenaje.
* Usar los informes de RW3 y RW5, por propósito, sala y clase. Informar
  demanda, inicios, completadas al corte y al final, fallos terminales,
  cancelaciones y tiempo perdido, demoras desde la llegada con p50, p95
  por rango superior y máximo, ganancias y pérdidas pareadas. No imputar
  cero a faltantes. Separar cancelaciones a la hora exacta de un ingreso
  exclusivamente ambiental de coincidencias con órdenes. Varios avisos
  simultáneos pueden cancelar una sola llamada.
* Informar presión CPU y GPU estimada con las ventanas móviles de 5 s de
  RW5. Un rechazo inmediato por ocupado es intento, no cómputo iniciado.
  Estos tiempos no incluyen el primer ASR ambiental ni carga del servidor.
* Exigir menos cancelaciones CPU en total. Bloquear ante diferencias de
  entradas, una finalización completa perdida por fila y etapa, más
  cancelaciones o descartes por propósito, peor p95 de revisión o señal
  por sala, o más de 6 inicios GPU o 2.250 ms reservados en 5 s. Separar
  los vetos por calendario y no compensarlos con mejoras de otro.
  Ningún resultado habilita una promoción.

## Reproducción

Desde el checkout verificado, con la cuenta de desarrollo en Linux.

```sh
cargo test --offline --locked -p nexa-brain --lib rw7 -- --include-ignored --nocapture --test-threads=1
```

El prefijo `RW7=` contiene únicamente agregados de la simulación.
