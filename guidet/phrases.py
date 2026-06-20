"""Static phrase banks: realistic UI strings, organized by context.

AI-authored at build time - plain Python lists, no runtime model calls, so
determinism is untouched (sampling goes through the global ``random`` module
in ``synth.phrase``). No trademarks; everything is generic app vocabulary.

Keys used by :func:`guidet.synth.phrase`:

``button``        action labels (buttons, menu actions)
``nav``           sidebar / tab / breadcrumb / footer-link items
``settings``      settings-row and form-field labels
``error_empty``   error banners + empty-state copy
``placeholder``   input placeholder text
``chat``          short natural chat messages
``heading``       card / page / dialog titles
``table_header``  column header captions
``file``          file and directory names (file trees, tables)
``product``       product / album / item tile titles
``kpi``           captions under big-number stats
``code``          identifiers / keywords for the editor archetype
``url``           address-bar style locations (browser chrome)
``menu``          application menu-bar items (File/Edit/View...)
``consent``       cookie-banner copy
``status``        status-bar segment tokens (Latin everywhere, like code)

Non-Latin banks (Russian, Greek) carry the categories where realistic UI
text differs by locale; numbers, dates, file names, code and URLs stay Latin
everywhere (matches real software). Arabic/Hebrew banks intentionally absent
for now (RTL locales are disabled in synth.py).
"""

BUTTONS = [
    "Save", "Save changes", "Save draft", "Cancel", "Apply", "Apply filters",
    "OK", "Got it", "Done", "Continue", "Next", "Back", "Skip", "Skip for now",
    "Submit", "Confirm", "Confirm order", "Delete", "Delete account", "Remove",
    "Edit", "Edit profile", "Update", "Upgrade", "Upgrade plan", "Download",
    "Download all", "Upload", "Upload file", "Browse", "Browse files",
    "Add", "Add item", "Add to cart", "Add member", "Add new", "Create",
    "Create account", "Create project", "New project", "New folder",
    "New message", "Sign in", "Sign up", "Sign out", "Log in", "Log out",
    "Register", "Reset password", "Forgot password?", "Change password",
    "Send", "Send invite", "Send message", "Reply", "Reply all", "Forward",
    "Share", "Share link", "Copy", "Copy link", "Paste", "Duplicate",
    "Archive", "Unarchive", "Restore", "Undo", "Redo", "Refresh", "Reload",
    "Retry", "Try again", "Learn more", "Read more", "Show more", "Show less",
    "View all", "View details", "See all", "Expand", "Collapse", "Open",
    "Close", "Dismiss", "Accept", "Accept all", "Decline", "Reject",
    "Approve", "Publish", "Unpublish", "Export", "Export CSV", "Import",
    "Print", "Search", "Filter", "Sort", "Clear", "Clear all", "Clear filters",
    "Reset", "Select all", "Deselect", "Mark all as read", "Mute", "Unmute",
    "Follow", "Unfollow", "Subscribe", "Unsubscribe", "Join", "Join now",
    "Leave", "Invite", "Invite team", "Connect", "Disconnect", "Sync now",
    "Install", "Uninstall", "Enable", "Disable", "Activate", "Deactivate",
    "Preview", "Play", "Pause", "Stop", "Record", "Checkout", "Buy now",
    "Place order", "Track order", "Get started", "Start free trial",
    "Book now", "Schedule", "Reschedule", "Assign", "Unassign", "Merge",
    "Compare", "Pin", "Unpin", "Report", "Block", "Allow", "Deny",
]

NAV_ITEMS = [
    "Home", "Dashboard", "Overview", "Inbox", "Messages", "Notifications",
    "Projects", "Tasks", "Calendar", "Reports", "Analytics", "Insights",
    "Settings", "Preferences", "Profile", "Account", "Team", "Members",
    "Users", "Groups", "Billing", "Invoices", "Payments", "Subscriptions",
    "Orders", "Products", "Inventory", "Customers", "Contacts", "Leads",
    "Sales", "Marketing", "Campaigns", "Audiences", "Files", "Documents",
    "Library", "Media", "Photos", "Videos", "Music", "Playlists",
    "Favorites", "Bookmarks", "History", "Recent", "Trash", "Archive",
    "Drafts", "Sent", "Spam", "Starred", "Explore", "Discover", "Search",
    "Help", "Support", "Help center", "About", "What's new", "Changelog",
    "Integrations", "Plugins", "Extensions", "API keys", "Webhooks",
    "Security", "Privacy", "Terms of service", "Privacy policy", "Contact us",
    "Careers", "Blog", "Docs", "Pricing", "Status", "Releases", "Activity",
    "Workspace", "Boards", "Backlog", "Sprints", "Issues", "Pull requests",
]

SETTINGS_ROWS = [
    "Email notifications", "Push notifications", "SMS alerts",
    "Desktop notifications", "Notification sounds", "Do not disturb",
    "Dark mode", "Compact view", "Show avatars", "Show previews",
    "Auto-play videos", "Auto-save drafts", "Autocorrect", "Spell check",
    "Two-factor authentication", "Login alerts", "Remember this device",
    "Require password on wake", "Session timeout", "Allow cookies",
    "Share usage data", "Personalized ads", "Location access",
    "Camera access", "Microphone access", "Sync across devices",
    "Background sync", "Offline mode", "Data saver", "High contrast",
    "Reduce motion", "Larger text", "Keyboard shortcuts", "Default browser",
    "Startup page", "Language", "Time zone", "Date format", "Currency",
    "First day of week", "Units", "Theme", "Accent color", "Font size",
    "Display name", "Username", "Email address", "Phone number",
    "Full name", "Company", "Job title", "Department", "Address",
    "City", "Country", "Postal code", "Website", "Bio", "Birthday",
    "Backup frequency", "Storage limit", "Download location",
    "Clear cache on exit", "Hardware acceleration", "Beta features",
    "Developer mode", "Verbose logging", "Crash reports",
]

ERRORS_EMPTY = [
    "No results found", "Nothing here yet", "No items to display",
    "No messages yet", "No notifications", "Your inbox is empty",
    "No files uploaded", "No recent activity", "No tasks assigned",
    "No upcoming events", "Your cart is empty", "No matches for your search",
    "Try adjusting your filters", "Try a different search term",
    "Something went wrong", "Something went wrong. Please try again.",
    "An unexpected error occurred", "Failed to load data",
    "Failed to save changes", "Could not connect to server",
    "Connection lost", "You appear to be offline", "Request timed out",
    "Page not found", "Access denied", "Permission required",
    "Session expired", "Please sign in again", "Invalid email address",
    "Password is too short", "Passwords do not match",
    "This field is required", "Required field", "Invalid value",
    "Name is already taken", "File is too large", "Unsupported file type",
    "Upload failed", "Payment declined", "Card expired",
    "Service temporarily unavailable", "Too many attempts. Try again later.",
    "Changes could not be saved", "Quota exceeded", "Link has expired",
]

PLACEHOLDERS = [
    "Search...", "Search files...", "Search anything...", "Search contacts...",
    "Search projects...", "Search or jump to...", "Type to search",
    "Filter results", "Filter by name", "Type a message", "Write a comment...",
    "Write a reply...", "Add a note...", "Add a description",
    "Add a comment...", "What's on your mind?", "Describe the issue",
    "Enter your email", "Enter your name", "Enter your password",
    "Confirm password", "name@example.com", "you@company.com",
    "Full name", "Phone number", "Company name", "Job title",
    "Street address", "City", "Postal code", "Card number", "MM/YY", "CVC",
    "Pick a username", "Choose a password", "Paste a link",
    "https://", "Add tags...", "Select an option", "Choose a file",
    "Untitled document", "Give it a title...", "Start typing...",
    "Ask a question...", "Amount", "0.00",
]

CHAT_MESSAGES = [
    "Hey, how's it going?", "Good morning!", "Morning!", "Hi there",
    "Hello!", "Hey!", "What's up?", "How was your weekend?",
    "Pretty good, thanks", "Not bad, you?", "All good here",
    "Sounds good", "Sounds good to me", "Works for me", "Perfect",
    "Great, thanks!", "Thanks a lot", "Thank you so much", "Thanks!",
    "No problem", "No worries", "Anytime", "You're welcome",
    "Sure thing", "Of course", "Absolutely", "Definitely", "Agreed",
    "Makes sense", "Good point", "Fair enough", "True",
    "On my way", "Be there in 10", "Running a bit late, sorry",
    "Just got here", "Where are you?", "Are you around?",
    "Can you talk now?", "Free for a quick call?", "Call me when you can",
    "I'll call you back", "In a meeting, will reply later",
    "Let me check", "Let me get back to you", "Give me a sec",
    "One moment", "Checking now", "Looking into it", "On it",
    "Done!", "Just finished it", "Sent you the file", "Check your inbox",
    "Did you get my email?", "Got it, thanks", "Received, thanks",
    "Can you send me the link?", "Here's the link", "See attached",
    "I'll send it over shortly", "Forwarding it now",
    "What time works for you?", "Does 3pm work?", "How about tomorrow?",
    "Let's do Thursday", "Can we move it to next week?",
    "Meeting moved to 2pm", "Don't forget the standup",
    "Are we still on for today?", "Yes, still on", "Confirmed",
    "I have to cancel, sorry", "Let's reschedule", "No rush",
    "Whenever you have time", "Take your time",
    "Did you see the update?", "Have you seen this?", "Look at this",
    "This is great", "Nice work!", "Well done!", "Awesome job",
    "Looks good to me", "LGTM", "Approved", "Ship it",
    "Found a small bug", "Can you review my PR?", "Reviewing now",
    "Tests are passing", "Build is green", "Deploy went out",
    "Something broke on staging", "Rolling back now", "Fixed it",
    "Try refreshing", "Works now", "Still not working for me",
    "What do you think?", "Any thoughts?", "Thoughts on this?",
    "I like it", "Not sure about this", "Let's discuss tomorrow",
    "Can we sync later?", "Quick question", "Never mind, figured it out",
    "Good catch", "My bad", "Sorry about that", "All fixed",
    "Lunch?", "Coffee break?", "Anyone up for lunch?", "I'm in",
    "Count me in", "Maybe next time", "Can't today",
    "Happy birthday!", "Congrats!", "Congratulations!", "Welcome aboard!",
    "Welcome to the team", "Nice to meet you", "Likewise",
    "See you tomorrow", "See you soon", "Talk later", "Gotta run",
    "Heading out", "Back in 5", "brb", "Back now", "Good night",
    "Have a great weekend", "You too", "Take care", "Safe travels",
    "How's the project going?", "Almost done", "Halfway there",
    "Should be ready by Friday", "Need any help?", "I can help with that",
    "Let me know if you need anything", "Will do", "Sure, send it over",
    "Sending now", "Uploading, one sec", "It's in the shared folder",
    "Remember to update the doc", "Updated", "Noted", "Ok", "Okay", "Yes",
    "Yep", "Yeah", "Nope", "Not yet", "Soon", "Today", "Tomorrow maybe",
]

HEADINGS = [
    "Welcome back", "Getting started", "Quick actions", "Recent activity",
    "Recent files", "Recent projects", "Latest updates", "What's new",
    "Overview", "Summary", "Highlights", "At a glance", "This week",
    "This month", "Today", "Upcoming", "Upcoming events", "Schedule",
    "Your tasks", "My tasks", "Assigned to you", "In progress", "Completed",
    "Pending review", "Needs attention", "Action required", "Suggestions",
    "Recommended for you", "Popular now", "Trending", "Top performers",
    "Team activity", "Team members", "Active users", "New signups",
    "Account settings", "Profile details", "Personal information",
    "Security settings", "Notification preferences", "Billing details",
    "Payment method", "Plan & usage", "Storage", "Connected apps",
    "Sign in to continue", "Create your account", "Reset your password",
    "Verify your email", "Two-step verification", "Almost there",
    "Confirm deletion", "Are you sure?", "Unsaved changes",
    "Share this project", "Invite your team", "Export options",
    "Sales overview", "Revenue", "Performance", "Traffic sources",
    "Conversion funnel", "Order history", "Shipping address",
    "Frequently asked questions", "Need help?", "Contact support",
]

TABLE_HEADERS = [
    "Name", "Title", "Description", "Status", "State", "Type", "Category",
    "Tags", "Owner", "Assignee", "Author", "Created by", "Updated by",
    "Date", "Created", "Updated", "Modified", "Due date", "Start date",
    "End date", "Last active", "Last login", "Amount", "Total", "Subtotal",
    "Price", "Cost", "Quantity", "Qty", "Size", "Duration", "Progress",
    "Priority", "Severity", "Stage", "Source", "Location", "Region",
    "Country", "Email", "Phone", "Role", "Team", "Department", "Project",
    "Version", "ID", "Order ID", "Invoice", "Reference", "Actions",
]

FILE_NAMES = [
    "invoice_2024.pdf", "invoice_march.pdf", "report_final.pdf",
    "report_final_v2.pdf", "quarterly_report.docx", "meeting_notes.docx",
    "budget_2025.xlsx", "expenses_q3.xlsx", "forecast.xlsx", "data.csv",
    "export.csv", "users_export.csv", "results_clean.csv", "metrics.json",
    "config.json", "package.json", "settings.yaml", "docker-compose.yml",
    "README.md", "CHANGELOG.md", "TODO.md", "notes.txt", "draft.txt",
    "main.py", "utils.py", "train.py", "model.py", "app.py", "test_api.py",
    "index.html", "styles.css", "app.js", "index.ts", "components.tsx",
    "server.go", "main.rs", "schema.sql", "migration_004.sql",
    "Makefile", ".gitignore", ".env.local", "requirements.txt",
    "logo.svg", "icon_512.png", "banner_v3.png", "screenshot_01.png",
    "photo_2231.jpg", "IMG_0457.jpg", "headshot_final.jpg", "diagram.png",
    "mockup_home.fig", "wireframes_v2.pdf", "slides_kickoff.pptx",
    "demo_recording.mp4", "interview_audio.mp3", "backup_full.zip",
    "archive_old.tar.gz", "release-1.4.2.dmg", "setup_x64.exe",
    "src", "docs", "assets", "node_modules", "build", "dist", "tests",
]

PRODUCT_NAMES = [
    "Wireless Headphones", "Noise Cancelling Earbuds", "Portable Speaker",
    "Mechanical Keyboard", "Ergonomic Mouse", "Laptop Stand", "USB-C Hub",
    "4K Monitor", "Webcam Pro", "Desk Lamp", "Standing Desk", "Office Chair",
    "Phone Case", "Screen Protector", "Fast Charger", "Power Bank",
    "Smart Watch", "Fitness Tracker", "Running Shoes", "Trail Backpack",
    "Yoga Mat", "Water Bottle", "Insulated Mug", "Travel Pillow",
    "Canvas Tote", "Leather Wallet", "Sunglasses", "Denim Jacket",
    "Cotton T-Shirt", "Wool Sweater", "Rain Jacket", "Winter Gloves",
    "Ceramic Mug Set", "Pour-Over Kettle", "Espresso Grinder",
    "Cast Iron Skillet", "Chef's Knife", "Cutting Board", "Mixing Bowls",
    "Scented Candle", "Throw Blanket", "Floor Lamp", "Wall Clock",
    "Picture Frame", "Indoor Planter", "Bookshelf", "Storage Bins",
    "Acoustic Guitar", "Drawing Tablet", "Sketchbook", "Gel Pen Set",
    "Board Game Night", "Puzzle 1000 pc", "Yoga Blocks", "Dumbbell Set",
    "Midnight Drive", "Golden Hour", "Echoes & Dust", "City Lights",
    "Morning Coffee Mix", "Acoustic Sessions", "Summer Anthems",
]

KPI_CAPTIONS = [
    "Total revenue", "Monthly revenue", "Net profit", "Gross margin",
    "Total sales", "Orders today", "New orders", "Pending orders",
    "Active users", "Monthly active users", "Daily active users",
    "New users", "New signups", "Total customers", "Returning customers",
    "Churn rate", "Retention rate", "Conversion rate", "Bounce rate",
    "Click-through rate", "Avg. order value", "Avg. session time",
    "Page views", "Unique visitors", "Total downloads", "Installs",
    "Open issues", "Closed issues", "Tickets resolved", "Avg. response time",
    "Uptime", "Error rate", "Requests per minute", "Storage used",
    "Bandwidth used", "Tasks completed", "Hours logged", "Team velocity",
    "Open invoices", "Overdue payments", "Subscriptions", "Trial users",
]

CODE_TOKENS = [
    "def", "return", "import", "from", "class", "self", "if", "else",
    "elif", "for", "while", "try", "except", "finally", "with", "as",
    "lambda", "yield", "async", "await", "None", "True", "False", "not",
    "and", "or", "in", "is", "pass", "raise", "assert", "global",
    "const", "let", "var", "function", "=>", "new", "this", "typeof",
    "interface", "type", "enum", "extends", "implements", "public",
    "private", "static", "void", "int", "float", "str", "bool", "string",
    "result", "data", "value", "items", "index", "count", "total", "args",
    "kwargs", "params", "config", "options", "ctx", "req", "res", "err",
    "user", "users", "name", "key", "keys", "node", "next", "prev", "tmp",
    "buf", "path", "filename", "payload", "response", "request", "client",
    "server", "session", "token", "cache", "queue", "stack", "batch",
    "get_user", "set_value", "fetch_data", "parse_args", "load_config",
    "save_state", "init_app", "handle_request", "on_click", "render",
    "update", "validate", "normalize", "to_json", "from_dict", "is_valid",
    "max_len", "num_items", "batch_size", "learning_rate", "n_epochs",
    "input_dim", "output_dim", "hidden_size", "dropout", "seed",
    "DEBUG", "VERBOSE", "DEFAULT_TIMEOUT", "MAX_RETRIES", "API_URL",
    "0", "1", "-1", "0.5", "100", "255", "1e-4", "()", "[]", "{}", "==",
    "!=", "+=", "->", "::", "&&", "||", "//", "#", "/*", "*/",
]

MENU_ITEMS = [
    "File", "Edit", "View", "Insert", "Format", "Tools", "Table", "Window",
    "Help", "Selection", "Go", "Run", "Terminal", "Debug", "Project",
    "Build", "Source", "Refactor", "Navigate", "Code", "Analyze", "Actions",
    "Bookmarks", "History", "Profiles", "Extensions", "Options", "Image",
    "Layer", "Filter", "Effects", "Object", "Type", "Modify", "Arrange",
    "Playback", "Library", "Track", "Clip", "Sequence", "Database", "Query",
    "Server", "Session", "Transfer", "Remote", "Message", "Mailbox",
]

CONSENT = [
    "We use cookies to improve your experience.",
    "This site uses cookies to analyze traffic and personalize content.",
    "We use cookies to deliver and improve our services.",
    "By continuing to browse, you agree to our use of cookies.",
    "We and our partners use cookies to personalize ads and content.",
    "Cookies help us understand how you use our product.",
    "This website stores cookies on your device to improve navigation.",
    "We value your privacy. Manage your cookie preferences below.",
    "Your privacy matters. Choose which cookies you allow.",
    "We use essential cookies to make this site work.",
    "We'd like to use optional analytics cookies to improve this site.",
    "Accept cookies for the best experience on our site.",
]

STATUS_TOKENS = [
    "Ready", "Done", "Connected", "Online", "Offline", "Syncing...",
    "Sync complete", "Saved", "All changes saved", "Up to date",
    "UTF-8", "UTF-16", "LF", "CRLF", "INS", "OVR", "Spaces: 4",
    "Spaces: 2", "Tab Size: 4", "Plain Text", "Markdown", "Python", "JSON",
    "3 items selected", "12 items", "248 items", "1 of 14", "Page 2 of 9",
    "Zoom: 100%", "100%", "125%", "Read-only", "Modified", "Recording",
    "No issues found", "2 warnings", "0 errors", "Branch: main",
    "Free space: 41.2 GB", "4.7 MB", "861 KB", "Last saved 12:40",
]

URLS = [
    "app.example.com/dashboard", "console.example.dev/projects",
    "mail.example.com/inbox", "docs.example.io/getting-started",
    "example.com/settings/profile", "shop.example.com/cart",
    "admin.example.org/users", "example.dev/api/reference",
    "drive.example.com/folders/work", "calendar.example.com/week",
    "github.example.dev/team/repo", "wiki.example.org/handbook",
    "analytics.example.io/reports/weekly", "status.example.com",
    "billing.example.com/invoices", "support.example.org/tickets",
    "localhost:3000", "localhost:8080/admin", "127.0.0.1:5000/docs",
    "staging.example.dev/build/1842", "app.example.io/boards/sprint-12",
]


# ------------------------------------------------------------------ russian --
RU_BUTTONS = [
    "Сохранить", "Сохранить изменения", "Отмена", "Отменить", "Применить",
    "Готово", "Продолжить", "Далее", "Назад", "Пропустить", "Отправить",
    "Подтвердить", "Удалить", "Изменить", "Редактировать", "Обновить",
    "Скачать", "Загрузить", "Добавить", "Добавить в корзину", "Создать",
    "Создать проект", "Войти", "Выйти", "Зарегистрироваться",
    "Восстановить пароль", "Сменить пароль", "Ответить", "Переслать",
    "Поделиться", "Копировать", "Вставить", "Архивировать", "Восстановить",
    "Повторить", "Попробовать снова", "Подробнее", "Показать все",
    "Показать ещё", "Свернуть", "Открыть", "Закрыть", "Принять",
    "Отклонить", "Одобрить", "Опубликовать", "Экспорт", "Импорт",
    "Печать", "Поиск", "Фильтр", "Сбросить", "Выбрать все", "Очистить",
    "Подписаться", "Отписаться", "Присоединиться", "Пригласить",
    "Подключить", "Установить", "Включить", "Отключить", "Оформить заказ",
    "Купить", "Начать", "Запланировать", "Назначить", "Закрепить",
]

RU_NAV = [
    "Главная", "Обзор", "Входящие", "Сообщения", "Уведомления", "Проекты",
    "Задачи", "Календарь", "Отчеты", "Аналитика", "Настройки", "Профиль",
    "Аккаунт", "Команда", "Участники", "Пользователи", "Оплата", "Счета",
    "Заказы", "Товары", "Склад", "Клиенты", "Контакты", "Продажи",
    "Файлы", "Документы", "Библиотека", "Медиа", "Фото", "Видео", "Музыка",
    "Избранное", "Закладки", "История", "Недавние", "Корзина", "Архив",
    "Черновики", "Отправленные", "Помощь", "Поддержка", "О программе",
    "Интеграции", "Безопасность", "Конфиденциальность", "Тарифы", "Блог",
]

RU_SETTINGS = [
    "Уведомления по почте", "Push-уведомления", "Звук уведомлений",
    "Не беспокоить", "Тёмная тема", "Компактный вид", "Автосохранение",
    "Проверка орфографии", "Двухфакторная аутентификация",
    "Запомнить устройство", "Геолокация", "Доступ к камере",
    "Доступ к микрофону", "Синхронизация", "Офлайн-режим",
    "Экономия трафика", "Высокая контрастность", "Крупный текст",
    "Горячие клавиши", "Язык", "Часовой пояс", "Формат даты", "Валюта",
    "Тема оформления", "Размер шрифта", "Имя пользователя",
    "Электронная почта", "Номер телефона", "Полное имя", "Компания",
    "Должность", "Адрес", "Город", "Страна", "Сайт", "О себе",
    "Частота резервных копий", "Очищать кэш при выходе", "Бета-функции",
]

RU_ERRORS = [
    "Ничего не найдено", "Здесь пока пусто", "Нет сообщений",
    "Нет уведомлений", "Нет недавних действий", "Корзина пуста",
    "Совпадений не найдено", "Попробуйте изменить запрос",
    "Что-то пошло не так", "Произошла ошибка", "Не удалось загрузить данные",
    "Не удалось сохранить изменения", "Нет соединения с сервером",
    "Соединение потеряно", "Похоже, вы офлайн", "Время ожидания истекло",
    "Страница не найдена", "Доступ запрещён", "Сеанс истёк",
    "Войдите снова", "Неверный адрес почты", "Пароль слишком короткий",
    "Пароли не совпадают", "Обязательное поле", "Имя уже занято",
    "Файл слишком большой", "Неподдерживаемый формат", "Ошибка загрузки",
    "Платёж отклонён", "Сервис временно недоступен",
]

RU_PLACEHOLDERS = [
    "Поиск...", "Поиск по файлам...", "Поиск контактов...", "Найти...",
    "Введите сообщение", "Напишите комментарий...", "Добавьте заметку...",
    "Добавьте описание", "Введите почту", "Введите имя", "Введите пароль",
    "Подтвердите пароль", "Полное имя", "Номер телефона", "Название компании",
    "Город", "Индекс", "Номер карты", "Выберите вариант", "Выберите файл",
    "Без названия", "Начните вводить...", "Задайте вопрос...", "Сумма",
]

RU_CHAT = [
    "Привет!", "Привет, как дела?", "Доброе утро!", "Добрый день",
    "Как выходные?", "Всё хорошо, спасибо", "Неплохо, а у тебя?",
    "Звучит отлично", "Меня устраивает", "Отлично, спасибо!", "Спасибо большое",
    "Не за что", "Без проблем", "Конечно", "Согласен", "Логично",
    "Хорошая мысль", "Уже еду", "Буду через 10 минут", "Немного опаздываю",
    "Ты где?", "Можешь говорить?", "Перезвоню позже", "Сейчас проверю",
    "Секунду", "Уже смотрю", "Готово!", "Только что закончил",
    "Отправил файл", "Проверь почту", "Получил, спасибо",
    "Скинь ссылку, пожалуйста", "Вот ссылка", "Во вложении",
    "Какое время удобно?", "Завтра подойдёт?", "Давай в четверг",
    "Перенесём на следующую неделю?", "Встреча в 14:00", "Ещё в силе?",
    "Да, в силе", "Подтверждаю", "Придётся отменить, извини",
    "Видел обновление?", "Посмотри на это", "Отличная работа!",
    "Молодец!", "Мне нравится", "Не уверен", "Обсудим завтра",
    "Быстрый вопрос", "Уже разобрался", "Моя ошибка", "Всё починил",
    "Обед?", "Я в деле", "Сегодня не могу", "До завтра", "До скорого",
    "Спокойной ночи", "Хороших выходных", "Взаимно", "Почти готово",
    "Будет готово к пятнице", "Нужна помощь?", "Могу помочь", "Хорошо", "Да",
]

RU_HEADINGS = [
    "С возвращением", "Начало работы", "Быстрые действия",
    "Последняя активность", "Недавние файлы", "Последние обновления",
    "Обзор", "Сводка", "На этой неделе", "Сегодня", "Предстоящие события",
    "Мои задачи", "В работе", "Завершено", "Требует внимания",
    "Рекомендации", "Популярное", "Активность команды", "Участники команды",
    "Настройки аккаунта", "Личные данные", "Настройки безопасности",
    "Настройки уведомлений", "Платёжные данные", "Способ оплаты",
    "Войдите, чтобы продолжить", "Создайте аккаунт", "Сброс пароля",
    "Подтвердите почту", "Подтвердите удаление", "Вы уверены?",
    "Несохранённые изменения", "Пригласите команду", "История заказов",
    "Частые вопросы", "Нужна помощь?", "Связаться с поддержкой",
]

RU_TABLE_HEADERS = [
    "Название", "Описание", "Статус", "Тип", "Категория", "Владелец",
    "Исполнитель", "Автор", "Дата", "Создано", "Обновлено", "Срок",
    "Сумма", "Итого", "Цена", "Количество", "Размер", "Длительность",
    "Прогресс", "Приоритет", "Этап", "Источник", "Регион", "Страна",
    "Почта", "Телефон", "Роль", "Команда", "Отдел", "Проект", "Версия",
    "Действия",
]

RU_KPI = [
    "Общая выручка", "Выручка за месяц", "Чистая прибыль", "Всего продаж",
    "Заказов сегодня", "Новые заказы", "Активные пользователи",
    "Новые пользователи", "Всего клиентов", "Отток", "Удержание",
    "Конверсия", "Просмотры страниц", "Уникальные посетители",
    "Всего загрузок", "Открытые задачи", "Закрытые задачи",
    "Время ответа", "Использовано места", "Задач выполнено",
    "Часов записано", "Открытые счета", "Просроченные платежи", "Подписки",
]

RU_MENU = [
    "Файл", "Правка", "Вид", "Вставка", "Формат", "Инструменты", "Таблица",
    "Окно", "Справка", "Выделение", "Переход", "Запуск", "Терминал",
    "Отладка", "Проект", "Сборка", "Закладки", "История", "Расширения",
    "Параметры", "Слой", "Фильтр", "Объект", "Изображение", "Сервер",
]

RU_CONSENT = [
    "Мы используем файлы cookie для улучшения работы сайта.",
    "Этот сайт использует cookie для анализа трафика.",
    "Продолжая просмотр, вы соглашаетесь с использованием cookie.",
    "Мы ценим вашу конфиденциальность. Настройте параметры cookie.",
    "Cookie помогают нам улучшать наш сервис.",
    "Мы используем только необходимые файлы cookie.",
    "Этот сайт сохраняет cookie на вашем устройстве.",
]


# -------------------------------------------------------------------- greek --
EL_BUTTONS = [
    "Αποθήκευση", "Αποθήκευση αλλαγών", "Ακύρωση", "Εφαρμογή", "Έγινε",
    "Συνέχεια", "Επόμενο", "Πίσω", "Παράλειψη", "Υποβολή", "Επιβεβαίωση",
    "Διαγραφή", "Επεξεργασία", "Ενημέρωση", "Λήψη", "Μεταφόρτωση",
    "Προσθήκη", "Προσθήκη στο καλάθι", "Δημιουργία", "Σύνδεση",
    "Αποσύνδεση", "Εγγραφή", "Επαναφορά κωδικού", "Απάντηση", "Προώθηση",
    "Κοινοποίηση", "Αντιγραφή", "Επικόλληση", "Αρχειοθέτηση", "Επαναφορά",
    "Δοκιμή ξανά", "Περισσότερα", "Προβολή όλων", "Άνοιγμα", "Κλείσιμο",
    "Αποδοχή", "Απόρριψη", "Έγκριση", "Δημοσίευση", "Εξαγωγή", "Εισαγωγή",
    "Εκτύπωση", "Αναζήτηση", "Φίλτρο", "Καθαρισμός", "Επιλογή όλων",
    "Εγγραφή τώρα", "Πρόσκληση", "Εγκατάσταση", "Ενεργοποίηση", "Αγορά",
]

EL_NAV = [
    "Αρχική", "Επισκόπηση", "Εισερχόμενα", "Μηνύματα", "Ειδοποιήσεις",
    "Έργα", "Εργασίες", "Ημερολόγιο", "Αναφορές", "Αναλυτικά", "Ρυθμίσεις",
    "Προφίλ", "Λογαριασμός", "Ομάδα", "Μέλη", "Χρήστες", "Χρεώσεις",
    "Τιμολόγια", "Παραγγελίες", "Προϊόντα", "Πελάτες", "Επαφές", "Πωλήσεις",
    "Αρχεία", "Έγγραφα", "Βιβλιοθήκη", "Πολυμέσα", "Φωτογραφίες",
    "Αγαπημένα", "Ιστορικό", "Πρόσφατα", "Κάδος", "Αρχείο", "Πρόχειρα",
    "Βοήθεια", "Υποστήριξη", "Ασφάλεια", "Απόρρητο", "Τιμοκατάλογος",
]

EL_SETTINGS = [
    "Ειδοποιήσεις email", "Ειδοποιήσεις push", "Ήχοι ειδοποιήσεων",
    "Μην ενοχλείτε", "Σκούρο θέμα", "Συμπαγής προβολή", "Αυτόματη αποθήκευση",
    "Ορθογραφικός έλεγχος", "Έλεγχος ταυτότητας δύο παραγόντων",
    "Απομνημόνευση συσκευής", "Πρόσβαση τοποθεσίας", "Πρόσβαση κάμερας",
    "Συγχρονισμός", "Λειτουργία εκτός σύνδεσης", "Εξοικονόμηση δεδομένων",
    "Υψηλή αντίθεση", "Μεγαλύτερο κείμενο", "Συντομεύσεις πληκτρολογίου",
    "Γλώσσα", "Ζώνη ώρας", "Μορφή ημερομηνίας", "Νόμισμα", "Θέμα",
    "Μέγεθος γραμματοσειράς", "Όνομα χρήστη", "Διεύθυνση email",
    "Τηλέφωνο", "Πλήρες όνομα", "Εταιρεία", "Θέση εργασίας", "Διεύθυνση",
    "Πόλη", "Χώρα", "Ιστότοπος", "Βιογραφικό",
]

EL_ERRORS = [
    "Δεν βρέθηκαν αποτελέσματα", "Δεν υπάρχει τίποτα εδώ",
    "Δεν υπάρχουν μηνύματα", "Δεν υπάρχουν ειδοποιήσεις",
    "Το καλάθι είναι άδειο", "Δοκιμάστε διαφορετική αναζήτηση",
    "Κάτι πήγε στραβά", "Παρουσιάστηκε σφάλμα", "Αποτυχία φόρτωσης",
    "Αποτυχία αποθήκευσης", "Δεν υπάρχει σύνδεση", "Η σύνδεση χάθηκε",
    "Η σελίδα δεν βρέθηκε", "Δεν επιτρέπεται η πρόσβαση",
    "Η συνεδρία έληξε", "Συνδεθείτε ξανά", "Μη έγκυρο email",
    "Ο κωδικός είναι πολύ μικρός", "Οι κωδικοί δεν ταιριάζουν",
    "Υποχρεωτικό πεδίο", "Το όνομα χρησιμοποιείται ήδη",
    "Το αρχείο είναι πολύ μεγάλο", "Μη υποστηριζόμενος τύπος",
    "Η πληρωμή απορρίφθηκε", "Η υπηρεσία δεν είναι διαθέσιμη",
]

EL_PLACEHOLDERS = [
    "Αναζήτηση...", "Αναζήτηση αρχείων...", "Αναζήτηση επαφών...",
    "Πληκτρολογήστε μήνυμα", "Γράψτε ένα σχόλιο...", "Προσθήκη σημείωσης...",
    "Εισάγετε email", "Εισάγετε όνομα", "Εισάγετε κωδικό",
    "Επιβεβαίωση κωδικού", "Πλήρες όνομα", "Τηλέφωνο", "Όνομα εταιρείας",
    "Πόλη", "Επιλέξτε αρχείο", "Χωρίς τίτλο", "Ξεκινήστε να γράφετε...",
    "Κάντε μια ερώτηση...", "Ποσό",
]

EL_CHAT = [
    "Γεια!", "Γεια, τι κάνεις;", "Καλημέρα!", "Καλησπέρα",
    "Όλα καλά, ευχαριστώ", "Μια χαρά, εσύ;", "Ακούγεται καλό",
    "Τέλεια, ευχαριστώ!", "Ευχαριστώ πολύ", "Παρακαλώ", "Κανένα πρόβλημα",
    "Φυσικά", "Συμφωνώ", "Καλή ιδέα", "Έρχομαι", "Φτάνω σε 10 λεπτά",
    "Αργώ λίγο, συγγνώμη", "Πού είσαι;", "Μπορείς να μιλήσεις;",
    "Θα σε πάρω μετά", "Το κοιτάζω τώρα", "Μισό λεπτό", "Έτοιμο!",
    "Μόλις τελείωσα", "Σου έστειλα το αρχείο", "Δες τα εισερχόμενα",
    "Το έλαβα, ευχαριστώ", "Στείλε μου το link", "Ορίστε το link",
    "Τι ώρα σε βολεύει;", "Αύριο είναι εντάξει;", "Πάμε Πέμπτη",
    "Η συνάντηση πήγε 2μμ", "Ισχύει για σήμερα;", "Ναι, ισχύει",
    "Πρέπει να ακυρώσω, συγγνώμη", "Είδες την ενημέρωση;", "Κοίτα αυτό",
    "Πολύ καλή δουλειά!", "Μπράβο!", "Μου αρέσει", "Δεν είμαι σίγουρος",
    "Το συζητάμε αύριο", "Γρήγορη ερώτηση", "Το βρήκα τελικά",
    "Λάθος μου", "Διορθώθηκε", "Μεσημεριανό;", "Μέσα", "Δεν μπορώ σήμερα",
    "Τα λέμε αύριο", "Καληνύχτα", "Καλό σαββατοκύριακο", "Επίσης",
    "Σχεδόν έτοιμο", "Θες βοήθεια;", "Εντάξει", "Ναι", "Όχι ακόμα",
]

EL_HEADINGS = [
    "Καλώς ήρθες ξανά", "Ξεκινώντας", "Γρήγορες ενέργειες",
    "Πρόσφατη δραστηριότητα", "Πρόσφατα αρχεία", "Τελευταίες ενημερώσεις",
    "Επισκόπηση", "Σύνοψη", "Αυτή την εβδομάδα", "Σήμερα", "Επερχόμενα",
    "Οι εργασίες μου", "Σε εξέλιξη", "Ολοκληρώθηκαν", "Προτάσεις",
    "Δημοφιλή τώρα", "Δραστηριότητα ομάδας", "Μέλη ομάδας",
    "Ρυθμίσεις λογαριασμού", "Προσωπικά στοιχεία", "Ρυθμίσεις ασφαλείας",
    "Προτιμήσεις ειδοποιήσεων", "Στοιχεία χρέωσης", "Τρόπος πληρωμής",
    "Συνδεθείτε για να συνεχίσετε", "Δημιουργία λογαριασμού",
    "Επαναφορά κωδικού", "Επιβεβαίωση διαγραφής", "Είστε σίγουροι;",
    "Συχνές ερωτήσεις", "Χρειάζεστε βοήθεια;",
]

EL_TABLE_HEADERS = [
    "Όνομα", "Περιγραφή", "Κατάσταση", "Τύπος", "Κατηγορία", "Κάτοχος",
    "Ανάδοχος", "Ημερομηνία", "Δημιουργήθηκε", "Ενημερώθηκε", "Προθεσμία",
    "Ποσό", "Σύνολο", "Τιμή", "Ποσότητα", "Μέγεθος", "Διάρκεια",
    "Πρόοδος", "Προτεραιότητα", "Στάδιο", "Πηγή", "Περιοχή", "Χώρα",
    "Τηλέφωνο", "Ρόλος", "Ομάδα", "Έργο", "Έκδοση", "Ενέργειες",
]

EL_KPI = [
    "Συνολικά έσοδα", "Μηνιαία έσοδα", "Καθαρό κέρδος", "Συνολικές πωλήσεις",
    "Παραγγελίες σήμερα", "Νέες παραγγελίες", "Ενεργοί χρήστες",
    "Νέοι χρήστες", "Συνολικοί πελάτες", "Ποσοστό διατήρησης",
    "Ποσοστό μετατροπής", "Προβολές σελίδας", "Μοναδικοί επισκέπτες",
    "Συνολικές λήψεις", "Ανοιχτά ζητήματα", "Χρόνος απόκρισης",
    "Χρήση αποθηκευτικού χώρου", "Ολοκληρωμένες εργασίες", "Συνδρομές",
]

EL_MENU = [
    "Αρχείο", "Επεξεργασία", "Προβολή", "Εισαγωγή", "Μορφή", "Εργαλεία",
    "Πίνακας", "Παράθυρο", "Βοήθεια", "Επιλογή", "Μετάβαση", "Εκτέλεση",
    "Τερματικό", "Έργο", "Δόμηση", "Σελιδοδείκτες", "Ιστορικό",
    "Επεκτάσεις", "Επιλογές", "Φίλτρο", "Αντικείμενο", "Διακομιστής",
]

EL_CONSENT = [
    "Χρησιμοποιούμε cookies για καλύτερη εμπειρία.",
    "Ο ιστότοπος χρησιμοποιεί cookies για ανάλυση επισκεψιμότητας.",
    "Συνεχίζοντας, αποδέχεστε τη χρήση cookies.",
    "Σεβόμαστε το απόρρητό σας. Διαχειριστείτε τις προτιμήσεις σας.",
    "Τα cookies μάς βοηθούν να βελτιώνουμε την υπηρεσία.",
    "Χρησιμοποιούμε μόνο τα απαραίτητα cookies.",
    "Ο ιστότοπος αποθηκεύει cookies στη συσκευή σας.",
]


BANKS = {
    "latin": {
        "button": BUTTONS,
        "nav": NAV_ITEMS,
        "settings": SETTINGS_ROWS,
        "error_empty": ERRORS_EMPTY,
        "placeholder": PLACEHOLDERS,
        "chat": CHAT_MESSAGES,
        "heading": HEADINGS,
        "table_header": TABLE_HEADERS,
        "file": FILE_NAMES,
        "product": PRODUCT_NAMES,
        "kpi": KPI_CAPTIONS,
        "code": CODE_TOKENS,
        "url": URLS,
        "menu": MENU_ITEMS,
        "consent": CONSENT,
        "status": STATUS_TOKENS,
    },
    "cyrillic": {
        "button": RU_BUTTONS,
        "nav": RU_NAV,
        "settings": RU_SETTINGS,
        "error_empty": RU_ERRORS,
        "placeholder": RU_PLACEHOLDERS,
        "chat": RU_CHAT,
        "heading": RU_HEADINGS,
        "table_header": RU_TABLE_HEADERS,
        "kpi": RU_KPI,
        "menu": RU_MENU,
        "consent": RU_CONSENT,
        # file/code/url/status stay Latin (matches real software)
    },
    "greek": {
        "button": EL_BUTTONS,
        "nav": EL_NAV,
        "settings": EL_SETTINGS,
        "error_empty": EL_ERRORS,
        "placeholder": EL_PLACEHOLDERS,
        "chat": EL_CHAT,
        "heading": EL_HEADINGS,
        "table_header": EL_TABLE_HEADERS,
        "kpi": EL_KPI,
        "menu": EL_MENU,
        "consent": EL_CONSENT,
    },
}
