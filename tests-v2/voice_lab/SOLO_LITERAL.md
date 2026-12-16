# SI2-L · Lectura literal de las islas sintéticas

## Protocolo propuesto el 16 de diciembre de 2026

Congelar estas reglas antes de consultar las lecturas. El objetivo es medir
cuántas coincidencias léxicas de [SI1](SOLO_ISLAND.md) contienen una única
frase completa de las familias de iluminación y hora del banco. El ensayo
no recibe etiquetas de verdad, sala, confianza, método, ID de onda ni audio.
Usar únicamente textos sintéticos de los bancos ya abiertos en SI1.

### Superficie y significado

- Normalizar mayúsculas, NFC y espacios ordinarios. Exigir un solo nombre
  inicial literal «Nexa», separado por espacio o coma con espacio opcional.
  Sin alias ni supresión de tildes sobre el nombre. Permitir un único signo
  final de punto, exclamación o interrogación. Una apertura española antes
  del nombre o del cuerpo exige el cierre correspondiente. Nunca convertir
  una pregunta en acción. Permitir una sola cortesía «por favor» o «porfa»
  al comienzo o al final del cuerpo, separada por espacio o coma.
- Toda la superficie restante debe corresponder a una sola de las reglas
  siguientes. Rechazar puntuación interior adicional, controles, citas,
  negaciones, correcciones, condiciones, repeticiones, otro destinatario,
  otros aparatos, indicaciones de tiempo diferido y frases múltiples.
  No reparar palabras ni concatenar recortes.
- Para conmutación admitir imperativos directos de prender, encender y
  apagar en voseo o formas simples compartidas con tuteo, con las formas
  rioplatenses en «me» y sus grafías sin tilde. Exigir «la luz» o «las
  luces», solas o «del escritorio», para on y off. Reservar room_on y
  room_off para «el escritorio» sin mención de lámpara. Para yellow exigir
  poner en imperativo, lámpara y adjetivo amarillo concordante antepuesto
  o pospuesto, o la terminación «de color amarillo». Corroborar con
  CommandGrammar sin sala de origen, incluidos dominio, operación, sala,
  distinción de grupo y parámetros. El único valor de color es RGB 255,255,0.
- Para state aceptar «cómo está» seguido del sujeto de iluminación, o una
  pregunta explícita con «está» y el participio prendida, encendida o
  apagada antes del sujeto. Exigir concordancia en plural y signo final
  de pregunta para la variante con participio. Para time aceptar «qué
  hora es», «qué hora tenemos» o «decime/dime la hora» y corroborar con
  parse_clock_query. Se permiten las grafías sin tilde. Conservar la
  distinción entre pregunta de estado y pedido de cambio.
- El destino here indica que el texto dejó implícita la sala de la luz.
  escritorio requiere mención explícita. time y las abstenciones none
  llevan destino none. Una frase vacía o fuera de cobertura es abstención.
  El alcance es intencionalmente pequeño. No se acredita autorización
  acústica, intención real, fuente, respuesta, acción ni confirmación.

### Transporte y comparación

Ejecutar en un directorio de trabajo de KZA con KZA_SOLO_TEXT_INPUT y
KZA_SOLO_TEXT_OUTPUT como rutas absolutas canónicas .jsonl fuera de Git.
La entrada es un archivo regular sin enlaces. La salida debe ser nueva
y privada con modo 0600. Ejecutar el siguiente filtro sin otros servicios.

```sh
cargo test -p nexa-brain --test solo_literal -- --ignored --exact synthetic_solo_literal_jsonl
```

Cada línea contiene un único objeto UTF-8 de hasta 16 KiB incluido su
terminador. De 1 a 4096 objetos con ordinal entero consecutivo desde cero
y text de tipo cadena. Rechazar claves duplicadas o adicionales, líneas
vacías y lotes incompletos en la secuencia sin publicar salida parcial.
Emitir un objeto por fila en el mismo orden con solo ordinal, intent y
target. Los diagnósticos no contienen texto, claves recibidas ni rutas.

El comparador externo conserva las huellas, orden y correspondencia de
recortes. Desglosar por banco y método el primer recorte cronológico de
cada onda, con ausencia como pérdida, y por separado la exposición de
cualquier recorte y las repeticiones. Un acierto en un pedido cubierto
exige pareja exacta de intención y destino. Separar direcciones opuestas,
cambios de destino, consultas y controles que se leerían como acciones.
Una coincidencia posterior no rescata el primer intento. Mantener los
denominadores y objeciones de SI1. Ningún resultado de esta prueba
habilita un cambio de producción.
