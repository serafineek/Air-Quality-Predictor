// Pobieranie danych jako plik CSV (separator średnik i BOM, żeby Excel poprawnie czytał polskie znaki).
function cell(value) {
  if (value == null) return '';
  let text = typeof value === 'number' ? String(value).replace('.', ',') : String(value);
  // Neutralizacja formuł arkuszowych (CSV injection) w polach tekstowych
  if (typeof value === 'string' && /^[\s]*[=+\-@\t\r\n]/.test(text)) {
    text = `'${text}`;
  }
  return /[;"\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function downloadCsv(filename, headers, rows) {
  const lines = [headers, ...rows].map((row) => row.map(cell).join(';'));
  const blob = new Blob(['﻿' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}
