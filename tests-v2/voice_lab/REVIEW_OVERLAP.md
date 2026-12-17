# RW12 · Un repaso breve durante la comparación de CPU

**Propuesto para el laboratorio.** Base `be63d61d`. Tokio en pausa y
dobles sintéticos de RW3. Ningún cambio de servicio, consentimiento, prioridad
de órdenes, retención o modelo. RW5 cambió la cadencia de señales y RW7–11
ensayaron excepciones de interrupción. El verificador de RW3 exige que cada
RPC empiece después de terminar la anterior. Esos contrastes no midieron
este solapamiento. No se aplica ninguna de sus políticas experimentales.

## Hipótesis y límites de la medición

Puede reducirse la demora de los repasos sin perder trabajo, aumentar la
presión ni dejar otra RPC de GPU pendiente ante una orden. En el worker de
esta base, `server.py:319–332,395–414` hace que SIGNAL_TRIAL use primero
el transcriptor de AMBIENT y luego el permiso de CPU de REVIEW.
`review.py:154–166,179–222` conserva un único permiso hasta el final
nativo, incluso tras cancelar. Si ya lo ocupa Large, el replay de la señal
devuelve ocupado y Turbo puede dar texto sin picos ni Silero. Brain no
reintenta por esa ausencia en una respuesta correcta
(`archive/signal_trials.rs:460–495`). El doble de RW3 sólo devuelve texto.
El experimento excluye esas señales del solapamiento deliberado. Tampoco
adelanta rellenos, que van por COMMAND. AMBIENT puede compartir el
transcriptor de COMMAND (`whisper_slot.py:299–343`).

## Única variante y controles

A conserva el consumidor habitual. B usa ese mismo consumidor y, durante
una comparación CPU que sigue en curso, concede una sola oportunidad al
cumplirse MIN_GAP desde su inicio. Sólo si sigue vigente la generación y
ventana privada, no hay actividad ni admisiones, se cumple IDLE, hay margen
de caducidad y el siguiente cupo normal admite un repaso AMBIENT de otra
fila. Abstenerse con rellenos pendientes, preferencia de otra comparación
o posible prioridad de una señal. Elegir el trabajo con la cola real.
No mirar costes, llamadas futuras, resultados ni sala para decidir.
Mantener los avisos de interrupción, conservación y purga, los presupuestos
de 18 y 2 s, el intervalo de 1 s entre todos los inicios y el reposo de
5 s. No retener un repaso más allá de su CPU ni prolongar ésta. Una sola
comparación CPU y a lo sumo una lectura GPU activas a la vez. Bajo las
duraciones fijadas hay margen de otro MIN_GAP antes del fin normal de CPU.
Verificar la cronología, las fichas al drenar y la reserva residual.

Repetir los 16 pares [RW11](REVIEW_IDLE_VALIDATION.md) con sus calendarios,
salas, servicio, desempate y orden A/B o B/A. Agregar cuatro pares con los
mismos costes y un calendario de presión. Cuatro ciclos de 64 s, con cuatro
conversaciones simultáneas en el segundo 0 y dos incompletas en el 4 de
cada ciclo. Índice de longitud i de 0 a 23 y sala (i + ciclo) módulo 4.
En ambos bloques conservar corte antes del fin nominal y drenaje de 600 s.
Si no se solapan trabajos exigir cronologías y resultados idénticos.

Como prueba adversa usar el inicio del calendario de presión y CPU de
4.573 ms, repaso de 215 ms y señal de 287 ms. A los 11.100 ms virtuales,
durante el repaso previsto, inyectar por separado actividad, pausa de
consentimiento y purga por salto civil de 24 horas. Exigir cancelación de
ambas llamadas en el mismo instante y ausencia de resultado tardío. Comprobar
también la prioridad del aviso en el instante de la oportunidad. Informar
en actividad el saldo de reserva GPU después del aviso, incluso si ya se
canceló la RPC. Es un límite potencial para un worker compartido. No mide
espera física, contención de hardware, efecto en una orden ni calidad ASR.

## Criterios fijados antes del contraste

Emitir por par llegadas, oportunidad realizada, terminaciones, pendientes al
corte, descartes, cancelaciones, ocupados, demoras por etapa y sala y presión
de CPU y GPU en las ventanas móviles semiabiertas de 5 s de RW5. La reserva
de una llamada cancelada llega hasta su fin previsto. Contar aparte señales
que coincidan con una reserva CPU, incluidas las canceladas que podrían seguir
ocupando el permiso. Ese cruce es exposición potencial, no pérdida constatada.
Rechazar si algún par pierde una finalización por fila y etapa, sube
cancelaciones, ocupados o descartes por etapa, empeora p95 de finalización
por sala y etapa, aumenta presión de inicios o reserva de CPU o GPU en 5 s,
o supera 6 inicios o 2.250 ms GPU en 5 s. También si B añade exposición
potencial de señal en una fila o de GPU en una llegada directa o en el
control de actividad. Exigir menor suma de demoras emparejadas de repaso
al menos en un bloque, sin aumento en el otro. Sin oportunidad, informar
empate. Un fallo de integridad invalida la medición. Incluso un resultado
favorable no habilita un cambio de producción.

```sh
cargo test --offline --locked -p nexa-brain --lib rw12 -- --include-ignored --nocapture --test-threads=1
```
