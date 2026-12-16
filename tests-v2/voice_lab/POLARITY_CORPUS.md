# VP1-D · Entrenamiento sintético de dirección y rechazo

## Protocolo previo a la generación

**Propuesto** el 16 de diciembre de 2026 sobre
`d56ba6e236994f0cf770e737ee93122d4e7a9623`. Este banco se destina sólo
al entrenamiento experimental de un clasificador acústico de tres clases.
No contiene grabaciones domésticas, no entrena modelos durante la generación
y no confiere autoridad para actuar. No se evalúa con estos recortes el
rendimiento final de ningún reconocedor.

### Matriz y separación

Construir 120 tríos, cada uno con un encendido (`on`), un apagado (`off`)
y un rechazo (`reject`). Las tres frases terminan en el mismo complemento.
El identificador de plantilla `d03-f07`, por ejemplo, designa el destino
3 y la estructura 7, con índices desde cero. El trío comparte voz, velocidad,
ambiente, semilla de mezcla, pausa añadida y márgenes. Cada texto se genera
con las tres voces Piper de ajuste y en dos ambientes. Son 360 textos únicos,
1080 síntesis antes de mezclar y 2160 recortes. Por cada voz y ambiente
debe haber 120 de cada clase. Cada plantilla aporta 18 recortes.

- Comprobar antes de sintetizar y durante la verificación que ninguna frase
  completa normalizada mediante `measure.words` se repita dentro de la matriz
  o pertenezca a `corpus.phrases` de tune, guard o holdout, a ninguno de los
  dos repertorios de [OFF_CONTRAST](OFF_CONTRAST.md) ni a las combinaciones
  íntegras de `name_controls`. En estos últimos incluir nombres competidores,
  antecedentes de cita o negación y el sufijo íntegro sin contexto. Sólo
  se cotejan textos declarados en código. No leer sus señales o resultados.
  La reserva ciega queda sellada y excluida incluso del cotejo.
- Voces 0, 1 y 2 de `corpus.VOICES["tune"]`, en orden daniela, ald y
  sharvard. Conservar hablante y escala temporal. Las seis huellas de pesos
  y configuración de `name_controls.voice_hashes()` tienen resumen SHA-256
  `27bc88cbed95e2f555c0d1f3d26d340318bdeeafcf3958b83162544d15068fbd`
  por `nbest.fingerprint`. No usar otros modelos ni cargar voces de reserva.
  Las voces de ajuste se compartirán con parte de las futuras evaluaciones,
  por lo que la separación textual no garantiza independencia de voz.

### Composición de los tríos

Destinos en orden, completos con sus artículos y complementos.

| d | Destino | d | Destino |
| ---: | --- | ---: | --- |
| 0 | el velador de nogal | 6 | el tubo del ropero |
| 1 | la luminaria del fondo | 7 | la linterna roja |
| 2 | el farol del porche | 8 | el plafón del vestíbulo |
| 3 | la lámpara de cobre | 9 | la baliza del portón |
| 4 | el foco del altillo | 10 | el aplique del quincho |
| 5 | la tira de neón | 11 | la bombilla de la vitrina |

Todo pedido empieza por «Nexa,» y contiene sólo un verbo de encendido
o apagado y un destino. Para las estructuras 0 a 7 usar, en orden,
«V», «V ahora», «ahora V», «por favor V», «V por favor», «V ya»,
«enseguida V» y «ya mismo V». Las estructuras 8 y 9 usan «V» y
«te pido V» con verbo en infinitivo.

Elegir prender o encender por la paridad de `d // 4 + f`. Para los
imperativos, sumar a d el desplazamiento de f en `0,1,3,2,1,2,0,3`
y tomar el residuo módulo 4. Se alternan voseo, tuteo, voseo con «me»
y tuteo con «me». Las diez formas escritas de encendido aparecen 12 veces
cada una y las cinco de apagado 24 veces cada una antes de sintetizar.

Para cada trío, el residuo de `d + f` módulo 10 elige el rechazo. Cada
categoría debe aparecer exactamente una vez por destino y 12 en total.

| Residuo | Motivo | Contraste |
| ---: | --- | --- |
| 0 | Negación | No prender o no apagar, en subjuntivo |
| 1 | Cita | «Ella dijo» antes de la petición |
| 2 | Otro nombre | Alexa, Nexo, Neza o Nexus en lugar de Nexa |
| 3 | Sin destinatario | Petición sin «Nexa» |
| 4 | Pago | «pagá», «paga», «pagame» o «a pagar» |
| 5 | Consulta de estado | «¿está encendido…?» o «¿está apagado…?» |
| 6 | Conversación | Relato en pasado |
| 7 | Contradicción | Dos direcciones opuestas con «o» |
| 8 | Segunda cláusula | Otra instrucción y luego encender o apagar |
| 9 | Sin verbo | Sólo el nombre y el destino |

El pago de un objeto puede sonar poco habitual. El contraste «a pagar»
y «apagar» no implica que un reconocedor pueda desambiguarlos por audio.
Nunca cortar una cita para fabricar una orden. No admitir por nombre
acústico, verbo aislado o una predicción del futuro clasificador.

### Señal congelada

Usar Piper local en CPU, un hilo por sesión ONNX, sin ruido de síntesis.
Reutilizar `off_contrast_bank.voice` y `corpus.render`. Para cada plantilla y
voz v, el índice `(d + 2*f + 2*v) % 6` selecciona una pausa adicional de
`0,0,0,160,320,480` ms. La mitad se lee de corrido. Con pausa, sintetizar
dos partes del mismo texto separadas por ese silencio después del nombre,
o tras la primera palabra cuando no lo hay. Conservar ambos fragmentos.
Todas las clases comparten pausa, incluida la ausencia de pausa.

Mezclar la misma síntesis con `corpus.mix` en los perfiles `near` y `far`,
sin voz de fondo. Semilla `410000 + 2*((12*v + d)*10 + f) + p`, donde
p vale 0 o 1. Cada recorte conserva exactamente 240 ms antes y 240 ms
después de los límites de fabricación de la síntesis, incluidas las
reflexiones del perfil lejano. El mismo destino final y márgenes idénticos
reducen atajos de clasificación. No se obliga a las locuciones a durar
lo mismo ni se supone que la prosodia y el ruido sean idénticos muestra
por muestra. Registrar la distribución de duración por clase y entorno.

Rechazar todo el banco si una señal completa con sus márgenes no cabe en
0,8 a 7,0 s, si está vacía o no es finita, si hay duplicados de PCM o si
faltan integrantes. No truncar, realinear ni descartar selectivamente
frases. Redondear y limitar al intervalo S16 a 16 kHz mono, little endian.

### Sellado y uso posterior

Comprobar las versiones locales de Piper 1.9.1, ONNX Runtime 1.32.0 y
NumPy 2.5.5 y registrar también SciPy. El resumen de las fuentes heredadas
`corpus`, `measure`, `experiment`, `name_controls`, `off_contrast_bank`,
`wake_contrast`, `nbest` y `phase_repeat_inputs`, por nombre con extensión
.py y SHA-256, es `3d00c5347d8956791ead1b24c4a6cf6ce16c5e37d258367e243b14074c9334dd`.
El generador requiere un checkout limpio y una ruta externa nueva.
Sellar fuentes, matriz, versiones y huellas del PCM sintético por ID.
El verificador comprobará el SHA-256 externo de run.json y toda la matriz
antes de entregar recortes. Debe rechazar alteraciones, omisiones, archivos
extra, enlaces y claves repetidas, sin cargar los modelos. Un HEAD posterior
con fuentes relevantes idénticas podrá leer el banco.

En el clasificador, dar a la predicción sólo el audio o su representación
acústica. Mantener fuera de las entradas de inferencia el texto, la clase,
el destino, la voz, la plantilla, el ambiente, el ID y el orden de lectura.
Conservar juntas las variantes de un mismo trío al separar plantillas y
excluir voces completas al validar generalización a otro hablante.

## Ejecución reproducible

El prerregistro es `d61f91e9422e9bfdafdb49e43541c0a4cd039a40`. Ejecutar
como `yo`, con el Python local del laboratorio y un destino inexistente.
No se requiere GPU. El generador verifica los modelos por nombre y huella
antes y después de usarlos. En una ejecución válida, el último renglón
es `complete 2160` seguido de la huella de `run.json`. Guardarla aparte.

```sh
umask 077
VP1=tests-v2/voice_lab/polarity_corpus.py
BANK="$L/rc34vp1-training"
python -B "$VP1" generate "$L/assets/voices" "$BANK"
```

Asignar a `RUN_SHA` la huella guardada por separado. La comprobación no
abre las voces ni usa el sintetizador. Debe terminar en `verified 2160`
con la misma huella y código cero. Un error devuelve código 2. La etapa
de síntesis identifica voz, plantilla y clase sin volcar textos.

```sh
python -B "$VP1" verify "$BANK" "$RUN_SHA"
```

### Formato y API

El directorio contiene únicamente `run.json` y los 2160 archivos
`<id>.s16le`, sin cabecera WAV. `inventory.cells` resume cada cruce de
voz, perfil, clase y pausa. `duration_ms` da los límites y percentiles
por clase y perfil. El control de separación compara 360 textos contra
296 referencias normalizadas distintas. La huella de las plantillas es
`64e9b53c79b109fca83d216eaee4a595eb2450d6c5308d59681d8a1207e68ea0`.
Los nombres rivales aparecen con ambas direcciones. En citas, rivales y
peticiones sin destinatario, la orientación de la petición incluida se
equilibra también por género gramatical del complemento.

Desde otro módulo del mismo laboratorio se usa la siguiente interfaz.

```python
from pathlib import Path
from polarity_corpus import verified

clips = verified(Path(bank), run_sha)
for identifier, label, voice, phrase, pcm in clips:
    assert label in {"on", "off", "reject"} and voice in (0, 1, 2)
    assert isinstance(pcm, bytes) and 25_600 <= len(pcm) <= 224_000
```

Devuelve una lista en orden de ID opaco, independiente del orden de
generación. La comprobación íntegra ocurre antes de entregar el primer
elemento. El máximo teórico de los búferes de PCM es 461,43 MiB, además
de metadatos y estructuras de Python. `phrase` agrupa todas las versiones
de una plantilla, por ejemplo `d03-f07`. Usar la misma conversión e
inferencia en todas las filas. Si hace falta una vista numérica, usar
`numpy.frombuffer(pcm, dtype="<i2").astype("float32") / 32768`.
El verificador comprueba los datos contra la huella confiable recibida
por separado. No reconstruye la síntesis ni certifica su naturalidad.
