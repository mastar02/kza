# WN13-S · Fórmulas completas en las entregas sintéticas BA15

Protocolo previo sobre `69f4f5a585636bc5e42890aca10336f455b066b7`.
Se pregunta qué cambia frente a la primera lectura neutral de Turbo al
medir [WN10](PRIVATE_LITERAL.md) sobre la publicación del detector. La
ventana de [WN5-E](WAKE_COMPLETE_WINDOW.md) mide otra población y otros
límites. No hay sus trazas en esta entrada ni una diferencia causal
atribuible al recorte. El acuerdo de dos ajustes que comparten arquitectura
y datos tampoco constituye evidencia independiente.

## Una pasada y una decisión por publicación

`summarize(bank, votes, readings)` opera en memoria sobre el banco de
[GR5](GRANITE_CTC.md) autenticado por el ejecutor. Mantener por separado
`current`, `observe` y `veto`, con las mismas 1.152 ondas BA15 por brazo.
Conservar hasta una entrega por onda y brazo. Verificar la grilla, la
correspondencia de ambas lecturas históricas y el orden de la primera
aparición de cada intervalo en los tres brazos. Exigir 521 intervalos y
la huella canónica de onda, inicio, fin y SHA del PCM
`9eddf90504f562f790904820b0d8c4725bbe046922337fe4f4082a9f0fc253cb`.
Un intervalo compartido usa el mismo índice y la misma primera lectura.
El ejecutor valida los bytes originales, vincula las dos series a sus
posiciones y exige repetición de entradas, votos e informe en ambos órdenes.

- `votes` es una lista por intervalo de tuplas de dos enteros estrictos.
  Desde 5.120 hasta 112.000 muestras inclusive, exigir una etiqueta y una
  banda de WN10. Cero en ambas indica abstención. Las etiquetas 1 a 4
  son encender luz, apagar luz, encender escritorio y apagar escritorio.
  Las bandas 1 a 3 indican el mayor piso de masa superado, desde 0,0001,
  0,01 y 0,1 respectivamente, con dominancia estricta de [WN9](WAKE_LITERAL.md)
  a cargo del productor. Fuera de duración exigir `None`.
- `readings` usa el contrato de [WLA3](WHISPER_LATERAL.md) para `base`,
  `wla1` y `wla2`. Sólo se considera una frase si el decodificador llegó
  a fin. La referencia operativa `turbo` es exclusivamente la primera
  lectura histórica. No sustituir por la relectura ni por `base`.
- Exigir cuatro palabras exactas con `measure.words`, tras normalización
  NFC. Nexa, uno de prende, encende, apaga, y la luz o el escritorio.
  Admitir espacios, coma opcional tras el nombre, énfasis inicial ¡ y punto
  o exclamación final opcionales. No reparar cortes, pagos, homófonos ni
  palabras de más. El objeto y el sentido salen de la fórmula entera.
- Informar las cuatro lecturas por separado y, por cada piso inclusivo
  `b` de 1 a 3, `wn10_b` sin filtro, `wla1_b` y `wla2_b` por acuerdo
  de WN10 con cada ajuste y `both_b` por acuerdo con ambos. Para este
  último exigir también igualdad de las cuatro palabras entre ajustes.
  La hipótesis principal es **both_3**. Nunca elegir brazo según resultados.
- En los cruces con ajustes vetar indicios en Turbo de negación o retiro
  (marcas WLA3), pago explícito, otro destinatario (rivales WLA2 y Nexia),
  cita o pregunta, nombre precedido de otras palabras, o verbo u objeto
  enfrentados. Conservar contadores separados. No otorgar a un silencio
  neutral valor de corroboración. Medir propuestas sin nombre inicial en
  Turbo. El texto de `base` sólo aporta un diagnóstico. No usar etiquetas
  de guion, tipo, geometría ni cobertura para decidir la propuesta.

## Recuentos y límites

En `arms[brazo]`, las particiones disjuntas son `literal` (64 pedidos
de claves 0, 4, 6 y 7), `variants` (64 pedidos de luz no literales),
`other_requests` (64) y `controls` (960). Desglosar las seis categorías,
las doce claves de pedido, los 64 apagados locales y el subconjunto
`off_literal` de 16. Los grupos y los brazos se solapan.

Separar ausencia de detección, detección sin entrega, selección, publicación,
duración admisible, abstención medida, límites inicial y final y bandera
de corte. Conservar entregas completas, parciales y sin intersección con
la referencia. Para cada regla contar propuestas, exposiciones, inversiones,
errores de objeto, aciertos de sentido y objeto y aciertos literales íntegros.
`correct_complete` exige referencia literal, ambos atributos correctos
y cobertura completa. `gained`, `lost` y `retained` se emparejan sobre
esas mismas ondas frente a Turbo. Separar las pérdidas por duración
inadmisible de una abstención medida. Registrar también propuestas nuevas
y desapariciones. No compensar pérdidas individuales con ganancias.

Descartar la principal en cada brazo ante cualquier exposición en control
u otro pedido no literal, inversión, error de objeto, propuesta en recorte
incompleto o marcado por pérdida de inicio, pérdida de acierto literal
íntegro o ausencia de ganancia en apagado literal local frente a Turbo.
Un solo brazo veta el conjunto. No producir identificadores, texto ni señal
en el informe. No concede facultades de admisión, interpretación ni acción,
y no estima rendimiento humano.
