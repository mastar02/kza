# ¿Qué distingue la señal tras «Nexa»?

Protocolo v1 fijado antes de la inferencia. Solo simulación local sobre
un banco sintético nuevo. El estudio mide una diferencia de sonido.
**Ninguna lectura puede autorizar un pedido.** No accede al hogar ni a
bancos de grabaciones. Las voces ya participaron en otros experimentos.
La reserva no es ciega y las voces no representan a los usuarios uruguayos.

## Grilla

Cada voz lee 24 pares, con seis objetivos por forma escrita «apagá»,
«apaga», «apagame» y «apagar». Los contrastes incluyen «pagá», «paga»,
«pagame», «a pagar», «a parar», «a para», «papá», «tapaba», «aprendé»,
«apagada», «apagado», «no apagues», «no la apagues», encendidos,
preguntas, citas, una corrección posterior y un nombre rival. Algunos
fragmentos de contraste sacrifican naturalidad para aislar sonidos.
`off_contrast_bank.py` fija textos y orden. Los dos conjuntos comparten
la referencia «Nexa, apagá la luz» frente a «Nexa, pagá la luz».
El resto cambia de complemento. No se consultan WAV anteriores.

Cada par usa la misma voz, velocidad, perfil y semilla en ambos lados.
Los perfiles de `corpus.mix` son cerca, lejos con ruido y reflexiones,
pausa tras el nombre de 160, 320, 480 o 720 ms, y otra voz sintética sobre
fondo tonal. La voz de fondo pertenece al mismo conjunto. Se recortan
siempre 24 bloques iniciales y 60 finales de 80 ms del relleno artificial
al fabricar cada WAV. La inferencia usa el WAV resultante completo sin
marcas de inicio o fin, a 16 kHz mono S16.

| Conjunto | Voces Piper | Pares con perfiles | WAV |
| --- | --- | ---: | ---: |
| Ajuste | daniela, ald, sharvard | 288 | 576 |
| Validación | claude, davefx | 192 | 384 |

En un par por voz y perfil se reutilizan deliberadamente los mismos bytes
de «Nexa, apagame …» para representar una cita cuyo contexto previo se
perdió. También se informan aparte «apagar/a pagar» y la pregunta con
idéntico texto. Un sintetizador puede producir diferencias prosódicas
accidentales entre homófonos. No concluir que se pueden distinguir en casa.

## Método congelado

La referencia es la lectura conservadora de `verb_ctc_phonemes` a 0,025.
La candidata suma caminos CTC desde el comienzo con el mismo control de
nombre y de pausa inicial de `ctc_crops`. Usa los 392 símbolos al calcular
el softmax, colapsa repeticiones antes de quitar blancos y nunca reinicia
la búsqueda en mitad de una frase. Solo recibe PCM. No se condiciona por
el contraste, la transcripción, el hablante ni la presencia de un verbo.

Se separan caminos con dos vocales en la frontera (/neksa apaɣa/) y con
una sola (/neksa paɣa/). La segunda forma también puede decir «pagá».
La primera consonante siguiente /d/ o /ð/ favorece el participio y una
rótica admite tanto el infinitivo como «a pagar». El competidor comprende
inicios de encendido, negación, pregunta, cita y palabras próximas. La
probabilidad se divide por la masa de nombre anclado. Un nombre rechazado
obliga a abstenerse. No se renormaliza entre candidatos.

1. Informar presencia amplia de la forma /apaga/ si su masa con una o
   dos vocales, excluyendo participios, alcanza 0,025 y supera cuatro
   veces la de participios y competidores.
2. Para evidencia de separación exigir dos vocales, continuación observada
   distinta de rótica y dental, al menos 0,025 y más de cuatro veces el
   resto de caminos clasificados, incluida toda vocal compartida. Se
   abstiene también si falta el contexto final. No basta para confirmar
   intención, negación tardía, objeto o destino.
3. No ajustar parámetros. Procesar primero ajuste y luego validación.
   Comparar pares completos en cada perfil y forma. Se tabulan solo lado
   objetivo, solo contraste, ambos y ninguno. Una mejora exploratoria
   exige en **ambos** conjuntos más pares con detección exclusiva del
   objetivo, sin perder detecciones objetivo ni aumentar cruces en
   contrastes frente a la referencia. Para este criterio se excluyen los
   objetivos en infinitivo y los gemelos de contexto cortado. Se conserva
   el desglose de todos los pares, incluidas esas excepciones.
4. Opcionalmente, transcribir con Turbo FP16 neutral, español, haz 5, sin
   pistas, contexto, VAD ni relleno extra. Comparar texto normalizado,
   nombre, verbo, omisiones, forma de pago, polaridad y «no» en los
   mismos bytes. No equiparar acuerdo con acierto. Los tiempos p50/p95/p99
   son de inferencia del WAV ya leído, sin captura ni despacho.
