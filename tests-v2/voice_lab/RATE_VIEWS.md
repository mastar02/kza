# Dos velocidades adicionales en el mismo recorte sintético

## Protocolo fijado antes de medir

Se investigará si un cambio pequeño de velocidad y tono permite que Turbo
recupere palabras perdidas. El experimento es exclusivamente acústico y de
transcripción. No consulta el hogar, no vuelve a ejecutar el detector, no
envía frases al cerebro y no modifica la reproducción del asistente.

1. Conservar los límites y el PCM mono a 16 kHz de cada recorte H90. En
   el ensayo separado de confusores conservar el WAV completo de cada
   control. Usar el primer texto neutral archivado y su tiempo original
   tras comprobar versiones, opciones, pesos, huellas, orden y longitudes.
   Se mide la conservación exacta de la lectura archivada. La estabilidad
   de una inferencia neutra repetida queda fuera del ensayo.
2. Generar dos vistas por entrada, fijas a 0,94× y 1,06×. Sus longitudes
   son el techo de N × 50/47 y N × 50/53, respectivamente. Aplicar en CPU
   el mismo filtro polifásico de sinc con ventana de Kaiser, parámetro 10
   y 48 lóbulos por lado. Compensar el retardo del filtro y usar ceros
   fuera del recorte. Mantener el nivel, limitando al intervalo de PCM
   normalizado y contabilizando cada muestra limitada. Alternar el orden
   de las vistas por recorte. No usar las etiquetas para transformar audio.
3. Decodificar ambas vistas con el mismo worker de Turbo FP16, GPU 0,
   español, haz de cinco, temperatura cero, sin vocabulario, indicaciones,
   contexto previo, VAD o relleno. Registrar por separado el remuestreo,
   el reconocimiento y la suma de tiempos de ambas vistas.
4. Normalizar como en el laboratorio. El nombre exige el primer token
   exacto `nexa`, sin alias. Medir por separado la coincidencia del texto,
   el nombre inicial, los marcadores negativos y los verbos de encendido o
   apagado. Una condición obtiene consenso con dos de tres lecturas. Para
   una condición conjunta, ambas partes deben coexistir en cada lectura
   que vote a favor. No se recomponen palabras ni se inventa confianza.
5. En H90 contar el primer recorte de cada caso una sola vez y mostrar
   las pérdidas anteriores a ASR. Procesar también publicaciones repetidas.
   En los confusores separar las menciones posteriores intactas, las citas,
   las negaciones, los nombres rivales y el contexto parcial o ausente.
   Las copias idénticas con prefijo eliminado no son pedidos ni errores
   de destinatario intactos. Ninguna métrica establece autorización.
