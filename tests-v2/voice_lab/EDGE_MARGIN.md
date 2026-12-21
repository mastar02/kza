# LP206 · Márgenes intermedios antes de una orden primaria

## Hipótesis y población del 21 de diciembre de 2026 UTC

LP200 comparó los inicios S0 y S3. Conservar 240 ms quitó cuatro
cortes de referencia en VD54. En la primera pasada CPU int8_float32,
dos versiones adaptadas perdieron tres palabras en el mismo pedido de
color. Turbo mantuvo la lectura. Los controles y la repetición de LP200
siguen siendo obligatorios. Se evalúa si un margen fijo intermedio
conserva la señal y evita degradar la transcripción en esos mismos
casos. La hipótesis parte de datos ya examinados y no constituye
validación independiente.

Reconstruir las 33 posiciones sintéticas de LP200, incluidas las que
no son pedidos. Usar los mismos tres bancos y las mismas señales
cuantificadas sin remuestreo ni relleno. S0 es el comienzo de 2.5.70,
S3 el de LP199, tres cuadros antes. Verificar ambos inicios y el final
común antes de derivar S1 y S2 con uno y dos cuadros de 1.280 muestras
adicionales, 80 y 160 ms. Son recortes del laboratorio. No demuestran
la conducta de una captura nativa con esos márgenes.

## Ensayo

1. Conservar la selección, posición, referencia, marcas fraccionarias,
   grupos y orden de LP200. Antes de inferir, comprobar los sellos de
   los dos inventarios y volver a calcularlos desde las ondas.
2. En S1 y S2 pasar los tres lectores locales de LP200 en el mismo orden
   con un hilo CPU y CUDA oculta. Invertir tanto orden de lectores como
   de cortes en la repetición. Usar por separado int8_float32 y float32.
   Registrar los seis sellos por precisión, coste y desacuerdos. No
   promediar repeticiones ni sustituir muestras.
3. Reutilizar S0 y S3 mediante sus lecturas verificadas de LP200 con
   la misma precisión. No aceptar como equivalentes dos conjuntos por
   su tamaño o por la suma de palabras. Comprobar identidad de posición,
   fuente, intervalo, lector y configuración. Medir S0 frente a cada
   margen y conservar los tres contrastes por separado. Informar pérdidas
   y ganancias por origen, orden y modelo, incluidas las regresiones en
   controles. Sólo se usa el intérprete inerte de FT58.
4. Mantener el veto por posición de LP200. Rechazar toda recomendación
   con pérdidas de aciertos o cobertura, riesgo nuevo, aumento de
   errores de palabras o inestabilidad. Exigir también que el margen
   propuesto conserve el tramo nominal de S3 siempre que S3 lo cubría.
   No escoger el mejor margen para cada frase ni asignar una clase sólo
   por el registro de un acierto en otro modelo. Separar acústica,
   transcripción y propuestas de interpretación. Ninguna de ellas prueba
   una acción segura o una respuesta correcta.

El ensayo no se conecta a la casa, no incluye conversaciones, no mide
latencia de respuesta, no cambia permisos ni autoriza el despliegue.
