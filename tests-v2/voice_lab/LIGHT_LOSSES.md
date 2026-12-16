# LL1 · Dónde se pierden los pedidos de luz

Protocolo propuesto el 16 de diciembre de 2026, fijado antes de abrir los resultados.
El análisis es retrospectivo y solo admite el laboratorio sintético de 2.5.33,
commit `6a24039335163fe177252a2bceba6771190d0641`. No lee la reserva ciega,
no ejecuta modelos ni Brain, no escucha audio ni modifica permisos. Los
recibos pertenecen a una casa simulada. El informe no habilita despliegues.

## Universo y comparación

La unidad es el WAV registrado, incluida toda frase que nunca generó un recorte.
Solo se usan `tune`, `guard` y `holdout` de `corpus.py`, con los manifiestos
de `ctc_crops.BANKS`. La cuadrícula tiene 348, 576 y 280 WAV respectivamente.
De los 1204 WAV, 70 piden encender o apagar una luz (`on`, `off`), 40 piden
el ambiente completo (`room_on`, `room_off`), 112 son otros pedidos y 982
son controles. Un ambiente completo incluye Cosmos y requiere ambos efectos
en su orden. Color, brillo, consultas y aclaraciones quedan fuera de los
denominadores de encendido y apagado.

- Conservar por separado los tres bancos y los tres perfiles de propuesta
  del modelo simulado (`silent`, `turn_on`, `turn_off`) con concurrencia 4.
  `silent` significa que no se fuerza una propuesta. Contar llamadas reales
  al doble de prueba por separado. El mismo WAV no suma tres observaciones
  independientes.
- Comparar `cur` (habitual) con `h90` por el mismo ID y SHA del WAV dentro
  de cada perfil. Mostrar ganancias, pérdidas y empates de detección,
  publicación, admisión y confirmación, más cambios de etapa y controles
  con efectos. Contrastar también cada propuesta con `silent` dentro del
  mismo modo. No elegir el mejor clip, perfil ni lectura a posteriori.
- Desglosar las dos direcciones, luz y ambiente completo, variante de frase
  e intensidad o contexto sintético (`near`, `far`, `pause`, `overlap`).
  Las voces y las variantes de una misma frase están relacionadas.
- Conservar todos los controles, aun sin verbo. Marcar aparte las negaciones,
  los dos sentidos en una frase, la dirección opuesta y las citas o menciones.
  Las citas y el habla referida se fijan por posición de frase, desde cero,
  antes de mirar el ASR. En `tune` son 53–55, en `guard` 8–12 y 34–37,
  en `holdout` 18–20, 23, 27, 28 y 31. Son subconjuntos superpuestos.

## Particiones e indicios

1. Mantener para cada WAV el veredicto de `measure.score`, con todas las
   publicaciones y todos los POST. La partición por etapa separa cero
   detecciones, detección sin selección y selección sin publicación. Con
   publicación se conserva la fase de la medida. Verificar que el total
   cierre en cada grupo. Un éxito de luz exige fase `confirmed`, plan
   exacto con el destino correcto, una sola publicación y recibos y efectos
   confirmados por el estado posterior según el contrato de `voice_lab.rs`.
   Una admisión, un POST o una respuesta hablada por sí solos no bastan.
2. Separar, en los pedidos de encendido y apagado fallidos, el primer
   recorte y su primera lectura pedida por Brain. Registrar en orden la
   ausencia de publicación o lectura pedida, texto vacío, coincidencia
   completa, diferencia limitada al nombre, dos sentidos o varios verbos,
   sentido inverso, verbo ausente, verbo distinto y resto del cuerpo.
   No adjudicar un error del reconocedor a un WAV sin lectura. Describir
   aparte los rechazos por ruta, motivo observable, comprobación de fin
   de frase y resultado del verificador. Un motivo ausente sigue ausente.
3. Como indicadores superpuestos, comparar el inicio del primer recorte con
   la marca sintética, un retraso mayor de 100 ms como en `measure.py`, fin
   temprano, inicio marcado como cortado, capturas disputadas y publicaciones
   múltiples. Un recorte tardío no prueba que haya perdido un verbo. Ninguna
   traza sin publicación identifica por sí sola qué filtro la impidió.
4. Usar la normalización y las sondas léxicas de `word_context_score.py`
   para el nombre literal inicial, cuerpo, verbo, polaridad y negación.
   Separar las lecturas primaria y secundaria consumidas de las disponibles
   sin consumir según `reads_used`. El verificador (`shadow`) se describe
   como aportado o ausente. Su texto no demuestra un veto. Registrar
   aparte `multi_rate_gate` y `reason`. Contar cada indicio una vez por
   WAV por fuente y declarar los recuentos por clip como tales.
5. Señalar como pistas para otra prueba las frases completas no confirmadas,
   los cambios limitados al nombre o al verbo y las coincidencias exactas
   de otra lectura con la referencia. Contrastar contra indicios de otro
   sentido, pérdida de negación, controles que adquieren un nombre y
   exposiciones en citas. No estimar cuántos pedidos se recuperarían al
   cambiar una regla. No se reconstruye el decisor de Brain.

## Integridad y privacidad

Las rutas se derivan de un directorio de laboratorio, tres nombres de banco,
dos modos y tres perfiles cerrados. No seguir rutas indicadas por archivos.
Verificar los siete SHA-256 independientes de los listados de `sha256sum`
antes de usar sus entradas. Las rutas absolutas de entrada solo sirven para
verificar el sufijo esperado y la raíz común. Rechazar enlaces simbólicos,
archivos duplicados, mezclas, perfiles o tipos incompatibles, entradas y
recibos ausentes, evidencia alterada o incompleta y cambios durante la lectura.

| Listado en rc33repair1 | SHA-256 fijado |
| --- | --- |
| output.pins | `4c9f5578652eaf6f25da6c464cecbe08f3b582d4b1d871c4a6af9fab0e5e8e4c` |
| cur-guard/input.pins | `aa59a921670b3787ebfc66e9c29a285372a5f05a6cef82d97aa4fab27c89ebd8` |
| cur-holdout/input.pins | `fbe6fc2909c515e980f29a5022b2119ce1b5d1d3e40e59980f39753c0ab99186` |
| cur-tune/input.pins | `d59f93156fd00006be044b4a8357a1fa88f2cca192893550dd8b14214e195040` |
| h90-guard/input.pins | `3ef2f1131ad383196c876208cf167ba4b475e637045c1d66691cb52384ee20fc` |
| h90-holdout/input.pins | `67af9d428ac23c74987382cf3c033f9d786f0a8b8e15896cf28a4b27fa0ca265` |
| h90-tune/input.pins | `76fb2f9c38504b2b24621e88277aac4dfc3e8976b28b1bf9606d66154aa47045` |

Validar la cuadrícula y sus WAV con `experiment.validate_bank`, los enlaces
de captura, lectura y política de `rebind_reads.py`, los recortes por ID y
posición, las huellas de entrada en cada recibo y los 18 informes completos
recalculados con `measure.py`. El límite de confianza son los listados
fijados y la evidencia ya registrada. No repetir la inferencia histórica.
Registrar hashes de las fuentes del análisis y la versión evaluada por separado.

Publicar únicamente al completar la validación. Incluir categorías, posiciones
o identificadores sintéticos, recuentos y huellas. Excluir frases, respuestas,
rutas privadas, datos de usuarios y muestras de audio. Un resultado inválido
debe terminar sin informe utilizable y con un mensaje acotado.
