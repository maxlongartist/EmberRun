# Dashboard assets

The server serves index.html, app.js and the prebuilt CSS directly. Rebuild the stylesheet after changing classes. Run these commands from a temporary directory with copies of input.css, app.js and index.html and copy only the resulting style.css back to web.

```sh
npm install tailwindcss@4.3.5 @tailwindcss/cli@4.3.5
npx tailwindcss -i input.css -o style.css --minify
```

Tailwind CSS is distributed under the included MIT license.
