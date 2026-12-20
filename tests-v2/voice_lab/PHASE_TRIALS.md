# FT78 · Primera lectura y efecto en la casa sintética

## Pregunta

¿Cuánto de la mejora léxica de FT69 llega a una intención cumplida cuando
el resto del recorrido se mantiene fijo? Es un contraste exploratorio.
Se conocen los resultados de FT64 y FT69. Ni las dos direcciones ni las
vistas de la misma onda son observaciones independientes.

## Diseño previo al cálculo de efectos

* Conservar las 1.204 ondas de BA1, las 312 entregas reales de la
  simulación FJ2 y las 892 ausencias. No estimar una activación nueva.
  Sólo las entregas son elegibles para el cambio de lectura.
* Usar la lectura histórica y Turbo con 0, 5, 160 y 165 ms a la izquierda
  según FT69. El control nativo y el histórico deben coincidir byte a byte.
  Antes de simular, cotejar el lote completo para las tres vistas comunes
  con FT64 en ambos sentidos, incluidas las tres medidas de calidad.
  Cualquier desvío invalida la corrida entera.
* Repetir 312 × 5 × 2 recorridos en el doble Rust aislado de FT63 con
  respuesta de modelo silenciosa. Misma sala, permisos sintéticos,
  intervalo, reloj, señal de salida y referencia. No se autoriza inferir
  respuestas de seguimiento o completar partes ausentes. Probar el
  ejecutable D de 2.5.58 indicado en `phase_trials.TARGET`.
* Medida principal en pedidos entregados, éxito completo en ambos órdenes
  frente a nativo. Para acciones exigir además efecto confirmado y
  cobertura total. Contar por separado ejecuciones en fragmentos,
  confirmaciones sin respaldo, duplicados y efectos en controles si
  ocurrieron en algún sentido. Conservar las pérdidas y ganancias pareadas,
  las cuatro entregas literales de apagado y la partición reservada.
  El aviso de intención de FT69 no equivale a una acción confirmada.
* Ningún resultado elige automáticamente una versión, un modelo o un
  umbral. Faltaría validar sobre la señal y el recorte de la sala, en
  presencia de locutores y ambientes diferentes.

## Reproducción

Con el árbol limpio, los archivos sintéticos originales de FT64 y FT69
y el ejecutable de pruebas indicado en el mismo checkout, desde
`tests-v2/voice_lab` con el entorno local de pruebas y red deshabilitada
para los modelos, ejecutar dos veces como usuario de desarrollo.

```sh
export PYTHONPATH="$PWD:$PWD/../../workers/nexa-ml/src"
seal=$(python -BsP -m phase_trials "$LAB" "$BIN" "$SHA256")
python -BsP -m phase_trials "$LAB" "$BIN" "$SHA256" --verify "$seal"
```

La primera ejecución crea `ft78-effects1` sin sobrescribir. La segunda
reconstruye las entradas, verifica los diez archivos de recibos y exige
el mismo informe y el mismo índice, sin ejecutar el doble ni el motor.
No se aceptan archivos de producción ni destinos físicos.
