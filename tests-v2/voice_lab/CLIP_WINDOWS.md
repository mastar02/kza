# W20 · Dinámica de nivel dentro del recorte

## Protocolo previo, 16 de diciembre de 2026 UTC

Propuesto. Un promedio de toda la señal puede ocultar una caída local.
Entre los 438 pares de 2.5.31 no había cuadros completos en cero, pero
hubo muestras cercanas al límite en 54 recortes del canal activo y
18 del alternativo. Medir si la energía se concentra en unos pocos
intervalos y cuándo un ajuste produce cambios de nivel. Mantener
separados los indicadores de captura y las transformaciones digitales.

### Definición del indicador

- Ampliar [los niveles privados](CLIP_LEVELS.md) solo en el trabajador
  de comparación. Usar el mismo PCM canónico S16/32768 a 16 kHz después
  del procesamiento de cada variante, sin silencio de relleno, de 1 a
  112.000 muestras. Medir bloques completos de 320 muestras (20 ms)
  desde la primera. Ignorar un resto solo para estos recuentos.
- Solo siete enteros sin signo, dentro de `levels.windows`. El objeto
  opcional está entero o ausente. Rechazar null, claves desconocidas,
  arreglos, booleanos, flotantes fuera del dominio de enteros, ausencias
  parciales y relaciones imposibles. Conservar los campos de `levels`.
- `blocks` vale `samples / 320` truncado. Usar suma de cuadrados entera
  sin redondear RMS. `quiet` cuenta bloques con suma ≤ 320 × 32² y
  `strong` con suma ≥ 320 × 512². Son niveles S16 de cerca de −60,2 y
  −36,1 dBFS. `near_full` aquí cuenta bloques con alguna muestra de valor
  absoluto ≥ 32.441. En el objeto padre sigue contando muestras.
- `gap_runs` cuenta rachas máximas de uno o más bloques quiet
  inmediatamente delimitadas por un bloque strong de cada lado.
  `gap_blocks` suma los bloques quiet en esas rachas y `max_gap` es
  el tamaño de la mayor, en bloques. Un bloque de nivel intermedio
  interrumpe la racha e impide usar ese lado como extremo. No unir
  ventanas entre recortes. Dos rachas pueden compartir un extremo.

### Contrato de integridad

Las dos fronteras, Web y panel, deben coincidir como mínimo en estas
comprobaciones. Evitar desbordamiento antes de calcular cotas.

1. `blocks == floor(samples / 320)`, `quiet + strong <= blocks` y
   `near_full <= strong`. Un solo valor cercano al límite basta para
   superar la energía fuerte. Sea `tail = samples % 320` y `n` la cantidad
   de muestras cercanas al límite del padre. Exigir
   `near_full <= n <= 320 * near_full + tail`.
2. `gap_runs <= gap_blocks <= quiet`. Cero rachas equivale a cero
   bloques de racha y máximo cero. Si hay rachas exigir
   `gap_runs + 1 <= strong`, `1 <= max_gap <= gap_blocks`,
   `max_gap + gap_runs - 1 <= gap_blocks <= max_gap * gap_runs`.
3. `strong <= samples - zeros`. Si `peak_abs <= 32` todos los bloques
   son quiet. Si `peak_abs < 512` no hay bloques strong. Si
   `zero_run == samples` se sigue cumpliendo esta regla.
4. El campo solo puede aparecer cuando una medición de niveles ya es
   válida. La petición privada admite `signal_windows: true` **solo**
   junto a `ambient_signals: true`, nunca en URL, otras vistas o RPC.
   Extraer ambas capacidades antes del RPC. Si falta la nueva, validar
   toda la página igualmente y retirar solo `windows` antes de responder,
   además de los filtros previos. Rechazar valor explícito distinto de
   true. Una respuesta de la versión previa sin ventanas sigue siendo
   válida. No ampliar permisos ni tamaños máximos. Recargar el panel
   después de revertir.

### Pruebas y límites

Verificar límites exactos, blancos digitales, alternancias, caídas con
extremo incompleto, restos, saturación negativa, longitudes máximas,
páginas completas, separación de clientes y regresión de tiempos. Comparar
la implementación en Rust con un cálculo independiente sobre señales
construidas y variantes. Evaluar las cuatro salas únicamente con permiso
vigente y en KZA. No recoger muestras nuevas por este cambio. Conservar
solo los recuentos en RAM junto a la revisión, sin series, posiciones,
texto adicional, identificadores ni descriptores de persona. Respetar
la pausa, borrado por revisión y caducidad de la fuente. Sin acciones
domésticas, cambios del firmware, ganancia de hardware o captura en vivo.

Una racha también puede ser una pausa natural o la reducción de ruido
del equipo. El indicador no identifica palabras, cortes USB, un hablante
ni la causa del silencio. Las señales breves o tenues pueden quedar
fuera de la definición. Una lectura de cero no descarta esos problemas.
La diferencia de recuentos entre canales no establece si ocurrieron en
el mismo instante. Mantener estas limitaciones en la interpretación.
