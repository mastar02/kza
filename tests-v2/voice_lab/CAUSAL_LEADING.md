# CV163 · Conservar el inicio sin aguardar otro cierre

Protocolo del 20 de diciembre de 2026 UTC. Sólo laboratorio sintético
de KZA. Esta exploración sigue a [CV162](CAUSAL_OVERLAY.md). Su hipótesis
surgió después de observar que las ganancias de cobertura en los pedidos
de los tres bancos procedían del comienzo de la frase. No corresponde
atribuir independencia a la validación ni a las voces ya utilizadas.

## Intervención

Conservar las 1.204 posiciones de BA1, las 240 de VD54 y las 1.536 de
VD86, incluidos los huecos. Se reconstruyen las capturas de LP159-Q
fijadas en CV162. Por posición se conserva la primera publicación del
brazo habilitado, con su extremo derecho exacto y sus restricciones.
Una posición sin publicación queda sin lectura. La actividad de voz
por sí sola jamás autoriza un pedido.

La elección sólo ve los puntajes Silero de cuadros completos ya acabados
al final del recorte nativo, antes de puntuar con marcas o texto. Si éste
termina a mitad de cuadro, el último puntaje queda fuera. Se comparan
tres comienzos, en orden fijo.

- `native` conserva el borde publicado.
- `early` explora la unión por la izquierda con el primer intervalo
  6 / 14 / 4 de CV162, incluso abierto, si se superpone estrictamente
  a la publicación. Nunca se sustituye por un intervalo posterior.
- `bounded` aplica esa ampliación sólo en un disparo primario único,
  sin ambigüedad, sin padre y sin veto de inicio. Se añaden como máximo
  seis cuadros. Si se cruzan cuatro segundos desde un recorte que cabía
  en ese límite o si se superan siete, se retiene el original completo.

Ningún brazo adelanta el final para cumplir un tope. Una ampliación de
`early` que exceda los siete segundos se informa aparte y conserva el
original para la transcripción. No se afirma que el audio previo exista
aún en el anillo real, pertenezca al mismo hablante o pueda utilizarse
en vivo. No hay cambio de autorización, sala ni arbitraje. La demora
de captura adicional se calcula en cuadros consumidos después del fin.
La de inferencia se mide aparte. No se simula con una espera de reloj.

## Mediciones y descarte

Contar por grupo de FT97 cuántos casos ganan inicio y cobertura completa,
cuántos conservan el veto, cuántas muestras se añaden dentro y fuera
de las marcas, y qué parte corresponde a controles y apagados literales.
Se descarta el informe si se acorta una toma, desaparece un veto,
cambia su final o se inventa una publicación. Las posiciones no generadas
siguen en el total y se distinguen de las no detectadas.

Para el reconocimiento usar las mismas llamadas locales de [WT102](CT2_TRANSFER.md).
Una clave por contenido de PCM mono f32le sin relleno ni cambio de nivel.
Recorrer cada banco por posición y brazo de captura en orden de primera
aparición. Comparar base, WLA1 y WLA2 de Turbo con sus puntuaciones propias,
en orden directo y luego inverso de motor y recorte. Un proceso por pasada,
GPU 0 de laboratorio en exclusiva, FP16, idioma español y sin conexión.
Verificar exportaciones, huellas de entradas y cada pasada por separado.
Medir tiempos del trabajador y del proceso, RSS y telemetría como WT102.

Puntuar sólo con el doble inerte de intención de FT58-I2. Registrar WER,
nombre inicial, frase exacta, intención y valores, sala cuando exista
referencia, pérdidas y ganancias por posición, desacuerdos entre órdenes
y propuestas en controles o sobre recortes parciales. Ni siquiera un
acierto de texto completo acredita una acción. Una nueva propuesta
peligrosa o una pérdida de protección impiden recomendar la variante.
Medir la cobertura y el reconocimiento por separado. No conectar estos
experimentos a la instalación ni usarlos para cambiar permisos.
