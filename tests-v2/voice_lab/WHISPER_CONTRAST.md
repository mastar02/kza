# WLA2 · Contrastar el destinatario sin suponerlo en la transcripción

## Protocolo del 17 de diciembre de 2026 UTC

[WLA1](WHISPER_TRANSFER.md) aprendió con muchos ejemplos dirigidos a
Nexa. Había un control por trío, pero las frases con otro nombre y
sin nombre eran sólo dos categorías de diez. En MA1 el ajuste ganó
40 primeras transcripciones exactas en 182 pedidos publicados y añadió
el nombre a doce primeras publicaciones de controles sin invocación.
Se investiga si un conjunto más equilibrado conserva las palabras de la
orden sin aumentar la exposición de frases que no piden una acción.

## Banco de ajuste suplementario

Construir 60 grupos de iluminación con objetos nuevos en español.
En cada grupo habrá seis frases. Dos comienzan con el nombre de la
asistente, para encender y apagar respectivamente. Elegir una de estas
dos direcciones, treinta grupos por sentido. Mantener el verbo y objeto
íntegros en tres variaciones. Una comienza con otro nombre, otra omite
el nombre y la tercera cita la propuesta en estilo directo. La última
frase niega expresamente la petición elegida. Usar Alexa, Nexo, Neza,
Nexus, Mexa y Nela diez veces por nombre, cinco en cada sentido. No
eliminar acentos o signos de puntuación de las referencias.

Exigir 360 frases diferentes según `measure.words` y separación de los
textos de [VP1-D](POLARITY_CORPUS.md) y sus exclusiones declaradas.
No tomar decisiones con ejemplos de evaluación ni abrir una nueva
reserva. Comprobar después los cruces de señales y textos con la
evaluación de WLA1. En caso de coincidencia de audio o referencia de
entrenamiento nueva con la evaluación, no entrenar con la matriz.
Mantener los cruces de voces y textos preexistentes de VP1-D publicados
como tales. La evaluación conocida se usa como contraste exploratorio.

Sintetizar con las mismas tres voces de ajuste de VP1-D, pesos, versiones,
método local de síntesis, perfiles cercano y lejano y límites de señal.
Por cada voz y grupo usar la misma pausa para las seis frases y ambos
perfiles. Elegir en `[0, 0, 0, 160, 320, 480]` ms la posición
`(grupo + 2 × voz) % 6` con índices desde cero. Mantener el mismo ruido
de mezcla por grupo, voz y perfil, con semilla
`520000 + 2 × (60 × voz + grupo) + perfil`. Usar los márgenes de 240 ms
y el mismo formato S16 LE a 16 kHz. No recortar para que entre una frase.

Generar dos veces en carpetas nuevas privadas fuera de Git, sin otra
fuente que las voces de ajuste. Cotejar los 2160 recortes entre ambas
generaciones y la identidad, metadatos, huellas y forma de cada elemento
al consumirlos. Nunca admitir recortes repetidos o tomar los tiempos de
medición como evidencia de que se reprodujo el contenido.

## Qué debe probarse antes de usar un ajuste

Registrar la receta completa de entrenamiento antes de empezar el ajuste.
Mantener las señales de evaluación y las publicaciones congeladas. Medir
primero el efecto de una hipótesis de transcripción. Una corrección en
una onda completa no recupera un pedido que nunca llegó al motor. Exigir
conservación de negaciones y de nombres ajenos y contabilizar cada
control nuevo expuesto, inversión, retroceso y frase truncada. Ningún
resultado de este banco habilita un pedido, una ampliación de permisos
o un cambio automático en la casa.
