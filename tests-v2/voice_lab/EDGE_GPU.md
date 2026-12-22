# LP236 · Cuatro inicios de un mismo recorte sintético en CUDA

## Hipótesis y población del 22 de diciembre de 2026 UTC

Comprobar si en GPU los 160 ms suplementarios conservan el tramo nominal
cubierto con 240 ms y evitan pérdidas frente a la entrega sin adelanto.
La sugerencia surgió al observar WLA2 con dos precisiones CPU en estas
mismas posiciones. Es una exploración sobre casos conocidos. Se informará
cada margen y modelo, también si contradice la hipótesis.

Congelar antes de adquirir las 33 posiciones de LP206, incluidos los
controles y los bancos sin cambios. Reconstruir con FT97 los dos
inventarios completos de LP200 y LP206 en orden VD54, BA1 y VD86.
Exigir sus huellas originales, mismo final, marcas, referencias y grupos.
El catálogo exterior contiene S0 y S3 (0 y 240 ms antes). El interior
contiene S1 y S2 (80 y 160 ms antes). No modificar las muestras, ampliar
el final ni alimentar la decisión con la referencia. Cada recorte único
se lee una vez por catálogo, modelo y sentido. Todo uso de ese recorte
sigue contado en su posición original.

## Adquisición y veto

1. Ejecutar WT102 local en CUDA 0 con float16, dos hilos CPU, un worker,
   opciones A y pesos congelados. Recorrer forward base, wla1 y wla2,
   después reverse wla2, wla1 y base. En forward leer primero el catálogo
   exterior y después el interior. En reverse invertir tanto los catálogos
   como sus recorridos. Cargar el mismo modelo por separado para
   cada catálogo con 2 s entre llamadas, fuera de sus relojes. Aplicar
   todos los controles de recursos originales en ambas cargas. Ante fallo
   descartar la celda entera. No reintentar selectivamente ni sobrescribir.
2. Sellar las dos lecturas juntas por celda en el directorio privado.
   Conservar allí salidas sintéticas, relojes y telemetría para reconstruir
   la comparación. El RSS es el máximo acumulado del proceso de esa celda.
   Medir el coste sobre señales únicas por catálogo con el reloj del worker,
   el tiempo transcurrido y el de CPU del proceso. Ninguno mide tiempo de
   GPU puro ni latencia percibida. No combinar con las mediciones CPU.
3. Verificar las seis celdas sin reconocimiento y pasar únicamente sus
   textos sintéticos al clasificador inerte FT58. Reconstruir S0 contra S3
   con LP200 y exigir paridad con el mismo panel en LP206. Comparar también
   S0 contra S1 y S0 contra S2. Preservar las reglas de EDGE_READS.md y
   EDGE_MARGIN.md. Una pérdida de acierto o cobertura, un aumento de errores
   de palabras, un riesgo nuevo o perder el tramo nominal íntegro de S3
   veta el margen. Una diferencia entre sentidos en texto o
   puntuaciones del margen o de S0 también lo veta, aunque otras posiciones
   compensen el total. Un solo veto en cualquier banco, sentido o modelo
   impide recomendar ese margen. No seleccionar una opción por frase.
4. Mantener una observación por posición en cada contraste. Las direcciones,
   las vistas y los grupos solapados no suman evidencia independiente. El
   informe publica agregados e índices sintéticos. No se mide cierre nativo,
   fin de decodificación, permiso, sala ni efecto de una orden. Sin captura
   real, red, servicios de la casa ni autorización de despliegue.

## Reproducción

Desde el checkout limpio del conductor, fijar PYTHONPATH con las rutas
absolutas workers/nexa-ml/src y tests-v2/voice_lab del WT102 limpio
d11eea34dd5334bccfee16bcf56c516b2b338f49, seguidas de tests-v2/voice_lab
del conductor. ROOT es la raíz privada 0700 externa a Git y BINARY el
router FT58 fijado por CS166. Mantener HF_HUB_OFFLINE=1 y
TRANSFORMERS_OFFLINE=1 siempre. Adquirir con el entorno offline WT102,
CUDA_VISIBLE_DEVICES=0, CUDA_DEVICE_ORDER=PCI_BUS_ID y OMP_NUM_THREADS=2.
El chequeo de procedencia FT58 previo y posterior se aísla en un proceso
sin GPU que sólo devuelve una huella. No ejecuta el router ni carga CT2.

- Adquirir cada celda con
  `python -BsuP -m edge_gpu ROOT BINARY ORDER ARM`. La última línea devuelve
  la huella de `lp236-ORDER-ARM/summary.json`.
- Con CUDA_VISIBLE_DEVICES vacío, verificar cada celda agregando
  `--verify CELL_SHA` y crear el informe con
  `python -BsuP -m edge_gpu ROOT BINARY PIN1 PIN2 PIN3 PIN4 PIN5 PIN6`.
  Proporcionar los seis sellos en el orden fijado. Comprobar
  `lp236-results/summary.json` repitiendo esa orden con
  `--verify REPORT_SHA`, sin volver a adquirir ni medir relojes.
