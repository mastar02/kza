# HF6-S · Fase de observación del otro canal

Experimento sintético propuesto el 16 de diciembre de 2026 sobre
`cc56aac20ff719fccd480a0689c9edd6c0258580`. HF5-C estudió ventanas
elegidas. Acá se contrasta cuándo llegan a existir y cuánto de un evento
quedaría sin observar por su posición. No se utiliza audio real ni se
activa una segunda vía. No se interpreta ni se autoriza una orden.

## Oportunidades y supuestos

La unidad es una racha de pares continuos ya admitidos, tras los 32 cuadros
de calentamiento de PC2 y con permiso y generación vigentes. El canal
activo cumple |S16| ≤ 1 durante toda la racha. Es una condición simulada,
sin atribuir un fallo del dispositivo. Un cuadro dura 80 ms. Numeramos
los límites en cuadros desde cero, intervalos [inicio, fin).

- HF5 toma los 25 cuadros anteriores al límite 75 inclusive de consumo
  y luego al 100, 125 y cada múltiplo de 25. Por tanto su primera ventana
  es [50,75). Una racha de 74 no da oportunidad.
- Densa, sólo como diagnóstico, conserva esas oportunidades y toma también
  las de los límites 25 y 50 si existen. Al salir del piso por un cuadro
  válido más alto, si hay al menos 25 cuadros y resto sin cerrar, agrega
  una única [n−25,n). Se conoce la salida en n+1. No usar ese nuevo
  cuadro como PCM, ni completar en una ausencia, corte o revocación.
  Nunca repetir la oportunidad de un múltiplo exacto.
- Simular evaluaciones disponibles. En el servicio hay un solo trabajador
  sin cola y un plazo de 500 ms. Separar como sensibles a ocupación las
  recuperaciones exclusivas del cierre si el disparo sería a menos de
  500 ms del múltiplo anterior con entregas regulares. Contar aparte las
  ausencias y los casos sin oportunidad. Un fallo del motor en el ensayo
  invalida la ejecución. La simulación no representa latencia o disponibilidad
  física, revocaciones en curso ni visibilidad de los totales. La consulta
  real sólo permite ver el último bloque completo de 750 cuadros y puede
  dejar un resultado pendiente hasta el bloque siguiente.

## Banco y fases fijas

- Verificar las 184 ventanas de [HF5-C](PEER_VOICE.md), serie SHA-256
  `628493071efafbbd670e42ab670f533aac3f65bb7fadd6ef5bebb10f386ab100`.
  Usar sólo los WAV de ajuste con las mismas huellas y conversión S16
  de HF5. Por orden de voz 0, 1 y 2, ítem 0 (encendido), 1 (apagado),
  18 (sin nombre), 43 (conversación), 55 (mención) y 56 (negación),
  perfiles cercano y lejano y niveles nominales 0,004 y 0,012. Ganancia
  única por combinación a partir del tramo de 32.000 muestras que empieza
  1.600 antes del inicio marcado. Conservar el fondo y reflejos originales.
  Sólo fuera de los límites del WAV completar con ceros. Contar ventanas
  con relleno, sólo ceros, sin marca directa y con marca.
- Duraciones consecutivas de 24, 25, 74, 75, 76, 87, 99, 100, 166, 274
  y 275 cuadros. El último caso dura 22 s y termina en múltiplo exacto.
  Las otras duraciones cubren frontera de elegibilidad, resto corto,
  medio y largo y una racha de 13,28 s.
- Para cada fuente y duración, desplazar el inicio de la marca por todos
  los cuadros enteros con solapamiento positivo. Si mide L muestras,
  empezar en `−((L−1)//1280)` y terminar en n−1. Separar frases íntegras,
  cortadas al entrar o salir y los casos con ambos bordes cortados.
  Distinguir explícitamente los inicios anteriores al primer chequeo,
  los posteriores al último múltiplo completo y la fase módulo 25.
  Como controles geométricos aparte en n=75, colocar el fin de la marca
  en cero o su inicio en el fin de la racha, 256 o 257 muestras antes.
  Estas cuatro posiciones por fuente nunca se suman al barrido principal.
- Como negativos sin habla repetir cada uno de los 40 fondos de HF5
  en mosaico de 25 cuadros exactos, una racha por fondo y duración.
  El recorte al cierre puede cruzar una unión artificial. No extrapolar
  a la frecuencia de falsos positivos en casa.

## Medición y límites

Silero de HF5 con la misma huella, ORT 1.24.3 CPU un hilo, misma función
de picos, estado y contexto cero en cada ventana. Una sola evaluación
por SHA-256 de PCM. Se comparten cálculos idénticos y se cobran todas
las oportunidades por política. No se deduplican las posiciones del ensayo.
Por ventana hay 62 inferencias completas de 512 muestras y 256 sin evaluar.
Pedir al menos tres cuadros consecutivos con pico ≥ 0,50. No cambiar ni
seleccionar ningún umbral por los resultados.

Para contar un evento marcado exigir un positivo que toque la marca en
la parte evaluada. No ignorar positivos en el resto de la racha. En los
negativos sin habla medir cualquier positivo. Informar por separado
posiciones sin oportunidad, sin contacto, contacto con resultado negativo,
ganancias y pérdidas pareadas, primeras oportunidades y cierres sensibles
a ocupación. Registrar el costo en ventanas lógicas, llamadas y trabajo
evitado por reutilización. No atribuir causalidad acústica al solapamiento
ni tratar réplicas o controles como observaciones independientes.

Exigir identidad del plan y los insumos, grilla completa y cero pérdidas
de cobertura frente al subconjunto HF5. Si no hay ganancias en pedidos
íntegros con n ≥ 75 o aparece cualquier exposición nueva sin voz,
el contraste no justifica otra evaluación de esta alternativa. Tampoco
se autoriza el cambio en caso de mejora.

## Reproducción

Desde un checkout limpio, con L absoluto fuera de Git y sin descargas.

```sh
p=tests-v2/voice_lab/peer_phase.py
out="$L/hf6-phase-rc43hf6s1"
PYTHONPATH="$L/rc38-ort124/site" python -B "$p" "$L" "$out"
python -B "$p" "$L" "$out" --verify "$seal"
```

La primera ejecución imprime el SHA-256 de `report.json`. La segunda
usa ese sello externo y regenera el plan, los intervalos y los agregados
sin ejecutar ONNX. Guarda únicamente resultados sintéticos fuera de Git.
No se persisten audios, textos de frases ni identificadores de la casa.
