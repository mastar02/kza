# AC991 · Voz y fondo en los intervalos publicados

Estudio exploratorio fijado el 23 de diciembre de 2026 UTC para investigar
una hipótesis de descarte. En la prueba con valores programados
[AC977](../../crates/nexa-audiod/tests/room_pipeline/channels/voice_threshold.rs)
tres votos de 0,35 entre los quince cuadros anteriores al disparo bastan
para publicar aun con silencio digital. Otra ruta acepta seis cuadros de
nivel alto con un pico de 0,10 en un cuadro posterior sin señal. Esto no
dice qué puntajes entregan los modelos ante estas situaciones. La pregunta
es cuántos intervalos publicados de pedidos y de controles carecen de
cuadros de voz, o contienen sólo fondo, con inferencias ya observadas.

## Material

Reabrir las 1.204 ondas sintéticas de BA1, las 156.963 observaciones de
[FT58](transfer_acoustics.py) y las cuatro series de GP789 verificadas
por [KS826](ssl_guard.py). Usar todas las posiciones de cada serie, en
orden directo e inverso. Las series consisten en la captura de referencia,
su repetición de control y dos niveles de presión. Las tres particiones
tienen exposiciones previas. No ajustar umbrales. Sin audios privados,
llamadas a motores, cambios de servicios ni contactos con dispositivos.

## Cálculo

Alinear por identidad, contenido de la onda y orden interno de cuadros.
Confirmar la correspondencia de los puntajes primario y secundario.
Los tiempos de inferencia de dos capturas de la misma onda pueden diferir.
Comprobar cada intervalo publicado, incluyendo los que no son la primera
entrega. El productor anota la primera posición coincidente del PCM en
pasos de 1.280 muestras. Clasificar como indeterminada cualquier señal
con más de una ubicación posible o con un cuadro parcial. Contar ambos
motivos si coinciden. No deducir el instante de activación a partir de
un puntaje que también puede aparecer en otro cuadro.

En el intervalo íntegro y único, contar todos los cuadros nativos de
80 ms con VAD ≥ 0,50, los de fondo con VAD < 0,20 y los intermedios.
Comparar en precisión de 32 bits. Contar por separado cero voz, fondo
total y silencio digital exacto. Distinguir primaria de multivelocidad y
primera publicación de posteriores. Informar el número de ondas, ausencias,
publicaciones múltiples, controles, F02 y F04 por partición y totales.
Separar publicaciones que conservan el inicio con tolerancia de 100 ms,
llegan al final anotado y no tienen marca de corte previo. Una onda con
más de una entrega puede contribuir a varias observaciones, sin duplicar
la cifra de pedidos.

## Límite de la conclusión

Contrastar por separado dos exclusiones hipotéticas en la primera entrega
medible, por fondo total y por ausencia de voz. Conservar los indeterminados.
Una pérdida en un pedido con cobertura íntegra impide recomendar la
exclusión. Cero controles retirados significa falta de mejora observada.
Se mantienen todos los vetos previos. Este recuento no estima un cambio
de captura, temporización, transcripción o efecto. Una repetición causal
debería pasar por el estado real del capturador y por la casa simulada.
Los cuadros son mono. No demuestran la disponibilidad de canales estéreo
ni que una persona haya hablado.
