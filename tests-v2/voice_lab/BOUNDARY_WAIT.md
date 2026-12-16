# EA2-W · Más tiempo para una segunda parte del pedido

## Prerregistro del 16 de diciembre de 2026 UTC

Experimento propuesto sobre `527afb00e399eb753fbf8180db1dcee873be58a7`,
con el veto de continuidad B de [EA2](BOUNDARY.md). Es una exploración
posterior a A/B/C. A 960 ms de pausa, A y B conservaron cero de 72
pedidos completos y C solo cambió un control en el banco. Las mismas
ondas sirven para aislar el mecanismo. No constituyen una reserva nueva.

La hipótesis es que algunas segundas partes ya están entrando cuando
vence el silencio ordinario. Exigir más silencio tras voz confirmada
podría conservarlas, con el riesgo de unir dos intervenciones y de
demorar el cierre. Se comparan contra B por separado las dos esperas
ya implementadas en `endpoint.rs`. No se elegirá una por frase.

| Brazo | `NEXA_EA_SETTLE_MS` | Espera adicional exigida por el veto de laboratorio |
| --- | --- | --- |
| B | variable ausente | ninguna |
| D | `800` | hasta cumplir 800 ms |
| E | `880` | hasta cumplir 880 ms |

El selector acepta exclusivamente esas dos cadenas ASCII cuando existe.
Vacío, espacios, signos, ceros iniciales, `0`, `720`, otra cifra o bytes
inválidos abortan antes de iniciar los modelos y de escribir resultados.
Solo lo lee `synthetic_boundary_audio`, con `hardware,voice-lab`.

El veto se aplica al cierre por silencio cuando ya hay al menos 240 ms
de VAD positivo **después** del pulso. Cuenta audio desde el último
cuadro con VAD o nivel fuerte, el más reciente. La espera no se suma al
silencio ya contado. Conserva la escucha mínima, el cierre por voz solo
en el prefijo, los topes y los 24 cuadros posteriores de B. Una pausa
de 960 ms puede superar ambas esperas, incluso con habla previa. El
ensayo excluye H90, incompatible con una espera distinta de cero en
`runtime.rs`. Ningún cambio en la vía de producción.

## Prueba del recorrido y repetición

El control corto usa cuadros de 80 ms numerados desde cero. Hay voz en
[32,45), el pulso termina en 37, la pausa ocupa [45,55) y la voz vuelve
en [55,57). Termina con fondo tenue hasta el cuadro 96 exclusivo. Debe
haber cero entregas sin pulso para cada brazo. Con pulso, B debe terminar
en 53 y D en 55, ambos con continuación. E debe terminar en 68 con cola
silenciosa. Los tres inicios deben coincidir. El doble de VAD permite
comprobar que el valor llegó a la captura sin usar ONNX.

Ejecutar dos réplicas por brazo en el mismo binario de Linux como
`yo`, p. ej. B-D-E y E-D-B, con el mismo modelo y manifiesto sellados
externamente. Cada invocación usa una ruta nueva. Conservar externamente
el commit, el selector o su ausencia, los pines, la réplica y la huella
del JSONL sin agregar campos a sus filas. Ejemplo desde el checkout con
`L`, `BANK` y `PIN` ya verificados por el lanzador.

```sh
set -eu
export NEXA_EA_ROOT="$L" NEXA_EA_BANK="$BANK" NEXA_EA_PIN="$PIN"
export ORT_DYLIB_PATH="$L/assets/lib/libonnxruntime.so"
cargo test -p nexa-audiod --features hardware,voice-lab --test boundary_audio
for slot in b1 d1 e1 e2 d2 b2
do
    case "$slot" in
        b*) unset NEXA_EA_SETTLE_MS ;;
        d*) export NEXA_EA_SETTLE_MS=800 ;;
        e*) export NEXA_EA_SETTLE_MS=880 ;;
    esac
    export NEXA_EA_OUT="$L/ea2-w-$slot.jsonl"
    cargo test -p nexa-audiod --features hardware,voice-lab --test boundary_audio \
        -- --ignored --exact synthetic_boundary_audio --nocapture
done
```

Exigir igualdad byte a byte de réplicas, equivalencia de B con su
serie anterior y 1.296 filas en el mismo orden. Comparar las mismas
huellas de WAV y de VAD, longitudes y extremos del pulso por ID.
Invalidar ante cualquier diferencia de entrada, una entrega sin pulso,
una segunda entrega, discrepancia de PCM con el WAV o cambio de inicio
entre entregas pareadas. Las réplicas no aumentan el denominador.

## Lectura de los resultados

Contar como completo un pedido entregado con `start <= onset`,
`clip.end >= end`, sin corte y con cola `quiet`. Separar faltantes,
cortes, pérdidas del inicio, cierre previo a la segunda parte,
cobertura parcial y colas `continued` o `unknown`. Comparar ganancias y
pérdidas por ID contra B en cada pausa, voz y perfil. Contar los 648
pedidos, los que tienen pausa positiva y los apagados (ítems 0 y 2)
por separado. En los 648 controles distinguir fonética, cita, negación
y corrección. Una exposición potencial es cualquier entrega sin corte
con cola `quiet`, aun parcial. Medir altas y bajas pareadas de exposición,
cobertura completa y cualquier cambio de recorte o veto.

Informar p50, p95, p99 y máximo en ms de `(clip.end - end) / 16` y del
cambio pareado de cierre `(clip.end - B.clip.end) / 16`. Separar cierres
antes del final, casos completos en ambos y recuperados. No imputar
latencia cero a los ausentes. Usar rango más próximo superior sobre
datos ordenados. Es demora de audio capturado, sin inferir tiempo de
respuesta de pared ni de reconocimiento.

Para justificar más ensayos exigir ganancias estrictas tanto en pedidos
con pausa como en apagados con pausa, sin perder ningún pedido completo
ni añadir exposición de control respecto de B. Vetar un deterioro en
controles o pedidos aunque el saldo sea favorable. Una demora adicional
superior a 240 ms en un pedido ya completo en ambos brazos requiere
revisar si se agregó otra intervención antes de seguir. Ese valor es
la diferencia entre 880 ms y los ocho cuadros de silencio del control
corto. Seguir cada recorte modificado hasta el reconocimiento y la
decisión simulada antes de concluir sobre utilidad o seguridad. Una
exposición geométrica no demuestra una acción. El pulso inyectado no
mide detección del nombre. Este estudio no habilita dispositivos ni
promoción.
