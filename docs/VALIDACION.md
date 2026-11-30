# Evidencia de verificación local

Revisión del 29 de noviembre de 2026, Python 3.12, macOS ARM.

- 19 pruebas de backend aprobadas: construcción de ventanas sin futuro, particiones ordenadas, métricas recalculadas desde las predicciones, invariancia ante cambios futuros, integridad de CSV, decisiones dentro del plazo, facturas sin solapamiento, validación de solicitudes, respuesta multiactivo y CSV/chat con parámetros elegidos.
- LSTM ejecutada realmente sobre USD/PEN: 198 predicciones, tres bloques y reajuste final. Tiempo de la primera ejecución aproximadamente 9.6 s. No se cargaron los archivos pickle heredados.
- Navegador Chromium: 320, 390, 834 y 1440 px; sin desbordamiento global ni errores JavaScript en la primera pasada. Navegación de teclado, foco visible, modo de movimiento reducido, error de conexión recuperable, exportación CSV, consulta multiactivo, selección LSTM y simulación de 19 facturas verificados.
- Axe 4.10.3: cero infracciones automáticas en Mercados y KambIA, a 390 y 1440 px (reglas WCAG 2 A/AA, 2.1 AA y 2.2 AA disponibles). Esto no reemplaza una auditoría manual completa. A 320 px con tamaño raíz al 200 % y espaciado de texto ampliado, se corrigieron etiquetas y botones: sin desbordamiento global en la comprobación final; las tablas conservan desplazamiento horizontal propio.
- Sintaxis JavaScript, diff sin errores de espacios y Ruff (E4, E7, E9, F e I) verificados.
- La conversación real con Groq y los permisos de micrófono dependen de credenciales/servicios externos y no se certifican con una prueba local sin clave.
- No se ha desplegado. La evaluación del docente y la votación no se pueden garantizar.
- El detector de estilo operó en modo degradado (sin parser HTML/CSS completo); no se considera prueba de conformidad de accesibilidad.

Referencias técnicas: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage y https://console.groq.com/docs/tool-use/local-tool-calling
