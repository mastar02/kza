# Sensibilidad del detector al nivel y al filtro de la misma señal

## Protocolo previo del 15 de diciembre de 2026

Estado `proposed`. Una variación de nivel puede cambiar las palabras en
Turbo. Antes de agregar otro cálculo al servicio privado, medir si también
cambia la evidencia acústica de nombre. El ensayo es local y exclusivamente
sintético. No incorpora audio de la casa, entrenamiento ni acciones.
No mide hardware estéreo, aceptación, recorrido continuo o tiempo en vivo.

- Fijar los bancos completos `tune`, `guard` y `holdout` por manifiesto y
  huellas WAV del laboratorio. Ya se usaron en pruebas anteriores. No
  elegir parámetros con estos resultados. Usar `named` y `request` de cada
  entrada para distinguir pedido, control con nombre inicial y control sin
  nombre inicial. Una mención posterior al inicio puede ser intencional
  en un control. Un cruce de umbral no es una acción.
- Tomar los primeros 87 cuadros completos de 80 ms del WAV a 16 kHz.
  Es el máximo intervalo emparejable en la revisión privada. No elegir el
  origen con el detector ni usar el final de voz anotado para cortar. Registrar
  las frases que aún no terminan en esa ventana y su desglose por grupo.
  El recorte de una negación deja de ser seguro para puntuar una acción.
- Comparar por entrada `neutral`, `peak` y `hp100`, las tres preparaciones
  de [SIGNAL_VIEWS.md](SIGNAL_VIEWS.md). Todas parten del mismo PCM16. Los
  dos ajustes necesitan el máximo de todo el intervalo. No son causales
  para decidir en qué instante empezar a escuchar.
- Ejecutar en CPU la receta privada `oww-p12-v1` sin compartir historia
  entre llamadas. Fijar máximos y posiciones de la cabeza primaria y P12.
  Comparar en precisión binaria de 32 bits con 0,40 y 0,90 respectivamente,
  sin calibrar. Mantener los máximos de la cola de contexto del comparador
  identificados aparte. No confundir la posición del máximo con el primer
  cruce. Rotar el orden de las tres vistas por entrada.
- Publicar recuentos por banco, perfil y grupo, ganancias y pérdidas pareadas
  frente a neutral, cambios de posición del máximo, p50, p95, p99 de cómputo
  y huellas del código, modelos, señal y resultados. Medir una primera
  llamada en frío aparte. Verificar que los casos de entrada y las fuentes
  no cambien bajo la ejecución. Un error invalida el resultado completo.
- Solo merece un nuevo ensayo como mejora de detección una preparación
  con al menos una ganancia en pedidos de ajuste y otra en primera reserva,
  sin pérdidas de pedidos y sin nuevos cruces en controles sin nombre en
  ninguno de los tres bancos, para la misma cabeza. Advertir los casos
  nuevos de controles con nombre por separado. No se permite promover una
  preparación ni autorizar acciones a partir de esta prueba.
