// Wspólne definicje: poziomy jakości powietrza, cechy pogodowe, algorytmy, formatowanie.

export const LEVELS = {
  good: {
    label: 'Dobry',
    advice: 'Powietrze jest czyste. Możesz spokojnie wyjść na zewnątrz.',
  },
  moderate: {
    label: 'Umiarkowany',
    advice: 'Osoby wrażliwe niech unikają długiego wysiłku na dworze.',
  },
  hazardous: {
    label: 'Niebezpieczny',
    advice: 'Przekroczony próg dobowy US EPA (35 µg/m³). Ogranicz długi wysiłek na zewnątrz, zwłaszcza osoby wrażliwe.',
  },
};

export const LEVEL_KEYS = ['good', 'moderate', 'hazardous'];
export const LABEL_TO_KEY = { Dobry: 'good', Umiarkowany: 'moderate', Niebezpieczny: 'hazardous' };

export const FEATURES = [
  { key: 'temperature', label: 'Temperatura', unit: '°C', step: 0.1, min: -60, max: 60 },
  { key: 'humidity', label: 'Wilgotność', unit: '%', step: 1, min: 0, max: 100 },
  { key: 'wind_speed', label: 'Wiatr', unit: 'km/h', step: 0.1, min: 0, max: 200 },
  { key: 'pressure', label: 'Ciśnienie', unit: 'hPa', step: 0.1, min: 850, max: 1100 },
];

// Pola opcjonalne: jeśli puste, model użyje typowej wartości z danych uczących.
export const OPTIONAL_FEATURES = [
  { key: 'wind_direction', label: 'Kierunek wiatru', unit: '°', step: 1, min: 0, max: 360 },
  { key: 'precipitation', label: 'Opady', unit: 'mm', step: 0.1, min: 0, max: 500 },
  { key: 'cloud_cover', label: 'Zachmurzenie', unit: '%', step: 1, min: 0, max: 100 },
];

export const FEATURE_BY_KEY = Object.fromEntries(FEATURES.map((f) => [f.key, f]));

// Grupy cech, dla których liczymy ważność (klucze jak w backendzie).
export const IMPORTANCE_LABELS = {
  temperature: 'Temperatura',
  wind: 'Wiatr',
  humidity: 'Wilgotność',
  pressure: 'Ciśnienie',
  precipitation: 'Opady',
  cloud_cover: 'Zachmurzenie',
  season: 'Pora doby i roku',
  history: 'Stężenia z poprzednich dni',
  mixing: 'Warstwa mieszania i słońce',
  location: 'Lokalizacja',
};

export const ALGORITHMS = [
  {
    key: 'xgboost',
    group: 'advanced',
    label: 'XGBoost',
    hint: 'Standard branżowy dla danych tabelarycznych: boosting z regularyzacją i losowaniem próbek.',
    params: [
      { key: 'n_estimators', label: 'Drzewa', defaultValue: 300, min: 50, max: 800 },
      { key: 'learning_rate', label: 'Tempo', defaultValue: 0.05, min: 0.01, max: 0.5, step: 0.01 },
      { key: 'max_depth', label: 'Głębokość', defaultValue: 6, min: 2, max: 12 },
    ],
  },
  {
    key: 'lightgbm',
    group: 'advanced',
    label: 'LightGBM',
    hint: 'Szybki boosting, który rozwija drzewa liść po liściu. Często najlepszy przy wielu cechach.',
    params: [
      { key: 'n_estimators', label: 'Drzewa', defaultValue: 400, min: 50, max: 800 },
      { key: 'learning_rate', label: 'Tempo', defaultValue: 0.05, min: 0.01, max: 0.5, step: 0.01 },
      { key: 'num_leaves', label: 'Liście', defaultValue: 31, min: 8, max: 128 },
    ],
  },
  {
    key: 'hist_gradient_boosting',
    group: 'advanced',
    label: 'Gradient Boosting (histogramowy)',
    hint: 'Boosting z biblioteki scikit-learn, uczy się na histogramach cech, więc jest szybki.',
    params: [
      { key: 'max_iter', label: 'Iteracje', defaultValue: 250, min: 20, max: 600 },
      { key: 'learning_rate', label: 'Tempo', defaultValue: 0.06, min: 0.01, max: 0.5, step: 0.01 },
      { key: 'max_depth', label: 'Głębokość', defaultValue: 8, min: 2, max: 20 },
    ],
  },
  {
    key: 'mlp',
    group: 'advanced',
    label: 'Sieć neuronowa (MLP)',
    hint: 'Wielowarstwowy perceptron uczony wsteczną propagacją, z wczesnym zatrzymaniem.',
    params: [
      { key: 'hidden_units', label: 'Neurony', defaultValue: 64, min: 8, max: 256 },
      { key: 'hidden_layers', label: 'Warstwy', defaultValue: 2, min: 1, max: 3 },
      { key: 'max_iter', label: 'Epoki', defaultValue: 200, min: 50, max: 500 },
    ],
  },
  {
    key: 'stacking',
    group: 'advanced',
    label: 'Zespół modeli (stacking)',
    hint: 'Las losowy, boosting i sieć neuronowa, a ich odpowiedzi łączy model nadrzędny. Najwolniejszy.',
    params: [
      { key: 'rf_trees', label: 'Drzewa lasu', defaultValue: 100, min: 30, max: 300 },
      { key: 'hgb_iter', label: 'Iteracje', defaultValue: 150, min: 30, max: 400 },
    ],
  },
  {
    key: 'random_forest',
    group: 'baseline',
    label: 'Random Forest',
    hint: 'Wiele drzew głosuje nad wynikiem. Stabilny punkt odniesienia.',
    params: [
      { key: 'n_estimators', label: 'Drzewa', defaultValue: 200, min: 10, max: 500 },
      { key: 'max_depth', label: 'Głębokość', defaultValue: 14, min: 1, max: 40 },
    ],
  },
  {
    key: 'gradient_boosting',
    group: 'baseline',
    label: 'Gradient Boosting',
    hint: 'Klasyczny boosting: drzewa uczą się kolejno, poprawiając błędy poprzednich.',
    params: [
      { key: 'n_estimators', label: 'Drzewa', defaultValue: 150, min: 10, max: 300 },
      { key: 'max_depth', label: 'Głębokość', defaultValue: 3, min: 1, max: 10 },
    ],
  },
  {
    key: 'decision_tree',
    group: 'baseline',
    label: 'Drzewo decyzyjne',
    hint: 'Pojedyncze drzewo. Najprostszy model, pokazuje, ile zyskują mocniejsze.',
    params: [{ key: 'max_depth', label: 'Głębokość', defaultValue: 6, min: 1, max: 30 }],
  },
  {
    key: 'rnn',
    group: 'recurrent',
    label: 'Sieć rekurencyjna (SimpleRNN)',
    hint: 'Zwykła sieć rekurencyjna przetwarzająca sekwencję ostatnich godzin w przód.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
  {
    key: 'birnn',
    group: 'recurrent',
    label: 'Sieć rekurencyjna dwukierunkowa (Bi-RNN)',
    hint: 'Dwukierunkowy RNN analizujący przeszłe okno czasowe jednocześnie w przód i wstecz.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
  {
    key: 'lstm',
    group: 'recurrent',
    label: 'Sieć LSTM (jednokierunkowa)',
    hint: 'Long Short-Term Memory z bramkami pamięci lepiej zapamiętuje dłuższe zależności czasowe.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
  {
    key: 'bilstm',
    group: 'recurrent',
    label: 'Sieć Bi-LSTM (dwukierunkowa)',
    hint: 'Dwukierunkowy LSTM łączący kontekst sekwencji godzinowej w obu kierunkach.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
  {
    key: 'gru',
    group: 'recurrent',
    label: 'Sieć GRU (jednokierunkowa)',
    hint: 'Gated Recurrent Unit - uproszczony wariant LSTM, szybszy przy zachowaniu jakości.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
  {
    key: 'bigru',
    group: 'recurrent',
    label: 'Sieć Bi-GRU (dwukierunkowa)',
    hint: 'Dwukierunkowy GRU przetwarzający okno szeregów czasowych w obu kierunkach.',
    params: [
      { key: 'hidden_size', label: 'Neurony', defaultValue: 32, min: 16, max: 128 },
      { key: 'seq_len', label: 'Okno (h)', defaultValue: 12, min: 4, max: 48 },
      { key: 'epochs', label: 'Epoki', defaultValue: 8, min: 3, max: 25 },
    ],
  },
];

export const ALGORITHM_GROUPS = [
  { key: 'advanced', title: 'Zaawansowane modele' },
  { key: 'recurrent', title: 'Sieci rekurencyjne (szeregi czasowe)' },
  { key: 'baseline', title: 'Punkty odniesienia (drzewa)' },
];

export const TABULAR_MODELS = [
  'xgboost',
  'lightgbm',
  'hist_gradient_boosting',
  'random_forest',
  'mlp',
  'decision_tree',
];

export const RECURRENT_MODELS = ['rnn', 'birnn', 'lstm', 'bilstm', 'gru', 'bigru'];

// Modele zaznaczone domyślnie (wszystkie drzewiaste, MLP i sieci rekurencyjne).
export const DEFAULT_SELECTED = [...TABULAR_MODELS, ...RECURRENT_MODELS];

export const METRICS = [
  { key: 'accuracy', label: 'Accuracy' },
  { key: 'balanced_accuracy', label: 'Balanced acc.' },
  { key: 'precision', label: 'Precision' },
  { key: 'recall', label: 'Recall' },
  { key: 'f1', label: 'F1' },
  { key: 'auc', label: 'AUC' },
];

export function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-';
  return Number(value).toLocaleString('pl-PL', {
    minimumFractionDigits: 0,
    maximumFractionDigits: digits,
  });
}

export function formatFixed(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '-';
  return Number(value).toLocaleString('pl-PL', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatPercent(fraction, digits = 0) {
  if (fraction === null || fraction === undefined || Number.isNaN(Number(fraction))) return '-';
  return `${formatNumber(Number(fraction) * 100, digits)}%`;
}

export function formatConfidence(fraction) {
  if (fraction === null || fraction === undefined || Number.isNaN(Number(fraction))) return '-';
  const n = Number(fraction);
  if (n >= 0.995) return '>99%';
  return formatPercent(n, 0);
}

export function formatCoord(lat, lon) {
  const la = Number(lat);
  const lo = Number(lon);
  if (Number.isNaN(la) || Number.isNaN(lo)) return '';
  return `${Math.abs(la).toFixed(4)}°${la >= 0 ? 'N' : 'S'} ${Math.abs(lo).toFixed(4)}°${lo >= 0 ? 'E' : 'W'}`;
}

// "2026-11-11T22:00" -> "11.11.2026, 22:00" (czas lokalny miejsca, bez przeliczania stref)
export function formatApiTime(value) {
  if (!value || !value.includes('T')) return value || '';
  const [date, time] = value.split('T');
  return `${date.split('-').reverse().join('.')}, ${time.slice(0, 5)}`;
}

export function formatDate(value) {
  if (!value) return '';
  return value.split('-').reverse().join('.');
}

export function apiError(err, fallback) {
  const detail = err?.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || d).join(' ');
  return fallback;
}

// Kody pogody WMO używane przez Open-Meteo -> krótki opis po polsku.
const WEATHER_LABELS = {
  0: 'Bezchmurnie',
  1: 'Przeważnie słonecznie',
  2: 'Częściowe zachmurzenie',
  3: 'Pochmurno',
  45: 'Mgła',
  48: 'Mgła osadzająca szron',
  51: 'Słaba mżawka',
  53: 'Mżawka',
  55: 'Gęsta mżawka',
  56: 'Marznąca mżawka',
  57: 'Marznąca mżawka',
  61: 'Słaby deszcz',
  63: 'Deszcz',
  65: 'Silny deszcz',
  66: 'Marznący deszcz',
  67: 'Marznący deszcz',
  71: 'Słaby śnieg',
  73: 'Śnieg',
  75: 'Silny śnieg',
  77: 'Ziarna śniegu',
  80: 'Przelotny deszcz',
  81: 'Przelotny deszcz',
  82: 'Ulewa',
  85: 'Przelotny śnieg',
  86: 'Silny przelotny śnieg',
  95: 'Burza',
  96: 'Burza z gradem',
  99: 'Burza z gradem',
};

export function weatherLabel(code) {
  return WEATHER_LABELS[code] ?? 'Brak opisu';
}

// "2026-11-12" -> "Czwartek" (południe, żeby strefa czasowa nie przesunęła dnia)
export function weekdayName(date) {
  const name = new Date(`${date}T12:00:00`).toLocaleDateString('pl-PL', { weekday: 'long' });
  return name.charAt(0).toUpperCase() + name.slice(1);
}

// "2026-11-12" -> "12.11"
export function shortDate(date) {
  const [, month, day] = date.split('-');
  return `${day}.${month}`;
}

