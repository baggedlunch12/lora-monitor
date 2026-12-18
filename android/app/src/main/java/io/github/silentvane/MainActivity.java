package io.github.silentvane;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.hardware.GeomagneticField;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
import android.net.ConnectivityManager;
import android.net.LinkAddress;
import android.net.LinkProperties;
import android.net.Network;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.Inet4Address;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * A window onto a SilentVane receiver (web.py --lan) on the local network.
 *
 * The receiver does the radio work; this shows its pages full screen, keeps the screen on, finds the
 * receiver on the Wi-Fi network, and lends the phone's GPS and compass to the direction-finding page.
 */
public class MainActivity extends Activity {
    static final int PORT = 9393;
    static final String PREFS = "receiver";

    WebView web;
    LinearLayout setup;
    EditText address;
    TextView status;
    ProgressBar busy;
    Button searchButton, backButton;
    String receiver;                      // http://host:port, without a trailing slash
    final Handler main = new Handler(Looper.getMainLooper());
    final AtomicReference<Location> fix = new AtomicReference<>();
    LocationManager locations;
    final LocationListener listener = location -> fix.set(location);
    SensorManager sensors;
    volatile double magnetic = Double.NaN;      // degrees clockwise from magnetic north
    volatile long turnedAt;
    final SensorEventListener compass = new SensorEventListener() {
        final float[] r = new float[9];

        @Override
        public void onSensorChanged(SensorEvent e) {
            SensorManager.getRotationMatrixFromVector(r, e.values);
            // Lying flat: where the top edge points. Upright, as on a chest mount: where the back faces.
            boolean flat = Math.abs(r[8]) > 0.7;
            double east = flat ? r[1] : -r[2], north = flat ? r[4] : -r[5];
            magnetic = (Math.toDegrees(Math.atan2(east, north)) + 360) % 360;
            turnedAt = System.currentTimeMillis();
        }

        @Override
        public void onAccuracyChanged(Sensor sensor, int accuracy) {
        }
    };

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        buildSetup();
        buildWeb();
        receiver = getSharedPreferences(PREFS, MODE_PRIVATE).getString("url", null);
        if (receiver != null) {
            address.setText(receiver);
            check(receiver, true);
        } else {
            showSetup("Looking for a receiver on this Wi-Fi network…");
            search();
        }
    }

    // --- screens ---------------------------------------------------------------------------------

    void buildSetup() {
        int pad = dp(20);
        setup = new LinearLayout(this);
        setup.setOrientation(LinearLayout.VERTICAL);
        setup.setPadding(pad, pad, pad, pad);

        TextView title = new TextView(this);
        title.setText("Connect to a receiver");
        title.setTextSize(22);
        setup.addView(title);

        TextView help = new TextView(this);
        help.setText("Start it on the Pi or Gateworks board with ./web.py --lan, on the same Wi-Fi network as this phone. "
                + "The receiver prints its address, for example http://192.168.1.20:9393");
        help.setPadding(0, dp(8), 0, dp(16));
        setup.addView(help);

        address = new EditText(this);
        address.setHint("http://192.168.1.20:9393");
        address.setSingleLine(true);
        address.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        address.setImeOptions(EditorInfo.IME_ACTION_GO);
        address.setOnEditorActionListener((v, action, event) -> { connectTyped(); return true; });
        setup.addView(address);

        Button connect = new Button(this);
        connect.setText("Connect");
        connect.setOnClickListener(v -> connectTyped());
        setup.addView(connect);

        searchButton = new Button(this);
        searchButton.setText("Search this network");
        searchButton.setOnClickListener(v -> search());
        setup.addView(searchButton);

        backButton = new Button(this);
        backButton.setVisibility(View.GONE);
        backButton.setOnClickListener(v -> showWeb(receiver));
        setup.addView(backButton, 0);

        busy = new ProgressBar(this);
        busy.setIndeterminate(true);
        busy.setVisibility(View.GONE);
        setup.addView(busy);

        status = new TextView(this);
        status.setPadding(0, dp(12), 0, 0);
        setup.addView(status);
    }

    @SuppressLint({"SetJavaScriptEnabled", "AddJavascriptInterface"})
    void buildWeb() {
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);       // the DF page's beeps
        web.addJavascriptInterface(new Bridge(), "LoraApp");
        web.setWebChromeClient(new WebChromeClient());      // without it, the pages' confirm() always says no
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri u = request.getUrl();
                if (receiver != null && sameServer(u, Uri.parse(receiver))) {
                    return false;
                }
                // Everything else (map links) opens in the phone's browser, away from the bridge.
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, u));
                } catch (Exception ignored) {
                }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) {
                    showSetup("Lost the receiver at " + receiver + ": " + error.getDescription()
                            + ". Is it still running, and is this phone on the same network?");
                }
            }
        });
    }

    static boolean sameServer(Uri a, Uri b) {
        return a.getHost() != null && a.getHost().equalsIgnoreCase(b.getHost()) && a.getPort() == b.getPort()
                && "http".equalsIgnoreCase(a.getScheme());
    }

    void showSetup(String message) {
        status.setText(message);
        ScrollView scroll = new ScrollView(this);
        if (setup.getParent() != null) {
            ((ViewGroup) setup.getParent()).removeView(setup);
        }
        scroll.addView(setup);
        setContentView(scroll);
        if (getActionBar() != null) getActionBar().show();
    }

    void showWeb(String url) {
        receiver = url;
        backButton.setVisibility(View.GONE);
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString("url", url).apply();
        if (web.getParent() != null) {
            ((ViewGroup) web.getParent()).removeView(web);
        }
        setContentView(web);
        web.setBackgroundColor(Color.TRANSPARENT);
        web.loadUrl(url + "/");
        if (getActionBar() != null) getActionBar().hide();
        askForLocation();
    }

    void connectTyped() {
        String t = address.getText().toString().trim();
        if (t.isEmpty()) return;
        if (!t.startsWith("http://") && !t.startsWith("https://")) t = "http://" + t;
        Uri u = Uri.parse(t);
        if (u.getHost() == null) {
            status.setText("That address doesn't look right. Try something like 192.168.1.20:9393");
            return;
        }
        if (u.getPort() == -1) t = "http://" + u.getHost() + ":" + PORT;
        check(t.replaceAll("/+$", ""), false);
    }

    /** Is a receiver at url? If so, show it; if not, say so (and search, if it was the saved one). */
    void check(String url, boolean searchIfNot) {
        busy.setVisibility(View.VISIBLE);
        status.setText("Connecting to " + url + "…");
        new Thread(() -> {
            boolean ok = isReceiver(url, 3000);
            main.post(() -> {
                busy.setVisibility(View.GONE);
                if (ok) {
                    showWeb(url);
                } else if (searchIfNot) {
                    showSetup("No receiver at " + url + ". Looking on this Wi-Fi network…");
                    search();
                } else {
                    showSetup("No receiver answered at " + url + ". Check it is running with --lan.");
                }
            });
        }).start();
    }

    // --- finding the receiver ---------------------------------------------------------------------

    static boolean isReceiver(String url, int timeoutMs) {
        HttpURLConnection c = null;
        try {
            c = (HttpURLConnection) new URL(url + "/api/status").openConnection();
            c.setConnectTimeout(timeoutMs);
            c.setReadTimeout(timeoutMs);
            if (c.getResponseCode() != 200) return false;
            InputStream in = c.getInputStream();
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) > 0 && out.size() < 1 << 20) out.write(buf, 0, n);
            String body = out.toString("UTF-8");
            return body.contains("\"radio_name\"") && body.contains("\"gain_max\"");
        } catch (Exception e) {
            return false;
        } finally {
            if (c != null) c.disconnect();
        }
    }

    /** This phone's IPv4 address and prefix length on its current network, or null. */
    LinkAddress ownAddress() {
        ConnectivityManager cm = (ConnectivityManager) getSystemService(Context.CONNECTIVITY_SERVICE);
        Network n = cm.getActiveNetwork();
        LinkProperties lp = n == null ? null : cm.getLinkProperties(n);
        if (lp == null) return null;
        for (LinkAddress a : lp.getLinkAddresses()) {
            if (a.getAddress() instanceof Inet4Address && !a.getAddress().isLoopbackAddress()) return a;
        }
        return null;
    }

    void search() {
        LinkAddress me = ownAddress();
        if (me == null) {
            showSetup("This phone isn't on a network. Join the receiver's Wi-Fi, then search again.");
            return;
        }
        searchButton.setEnabled(false);
        busy.setVisibility(View.VISIBLE);
        status.setText("Searching " + me.getAddress().getHostAddress() + "'s network…");
        new Thread(() -> {
            String found = scan(me);
            main.post(() -> {
                searchButton.setEnabled(true);
                busy.setVisibility(View.GONE);
                if (found != null) {
                    address.setText(found);
                    showWeb(found);
                } else {
                    showSetup("No receiver found on this network. Start it with ./web.py --lan, or type its address.");
                }
            });
        }).start();
    }

    /** Ask every address in the phone's subnet (at most 1024 of them) whether it is a receiver. */
    static String scan(LinkAddress me) {
        byte[] b = me.getAddress().getAddress();
        int ip = ((b[0] & 255) << 24) | ((b[1] & 255) << 16) | ((b[2] & 255) << 8) | (b[3] & 255);
        int bits = Math.max(22, Math.min(30, me.getPrefixLength()));
        int mask = -1 << (32 - bits), base = ip & mask, count = 1 << (32 - bits);
        List<String> hosts = new ArrayList<>();
        for (int i = 1; i < count - 1; i++) {
            int h = base + i;
            if (h == ip) continue;
            hosts.add(((h >>> 24) & 255) + "." + ((h >>> 16) & 255) + "." + ((h >>> 8) & 255) + "." + (h & 255));
        }
        AtomicReference<String> found = new AtomicReference<>();
        ExecutorService pool = Executors.newFixedThreadPool(48);
        for (String h : hosts) {
            pool.execute(() -> {
                if (found.get() != null) return;
                String url = "http://" + h + ":" + PORT;
                if (isReceiver(url, 700)) found.compareAndSet(null, url);
            });
        }
        pool.shutdown();
        try {
            pool.awaitTermination(60, TimeUnit.SECONDS);
        } catch (InterruptedException ignored) {
        }
        pool.shutdownNow();
        return found.get();
    }

    // --- the phone's GPS, for the DF page -----------------------------------------------------------

    void askForLocation() {
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.ACCESS_FINE_LOCATION,
                    Manifest.permission.ACCESS_COARSE_LOCATION}, 1);
        } else {
            startLocation();
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        startLocation();
    }

    @SuppressLint("MissingPermission")
    void startLocation() {
        if (checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) != PackageManager.PERMISSION_GRANTED
                && checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
            return;
        }
        locations = (LocationManager) getSystemService(Context.LOCATION_SERVICE);
        for (String p : new String[]{LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER}) {
            try {
                if (!locations.isProviderEnabled(p)) continue;
                Location last = locations.getLastKnownLocation(p);
                if (last != null && (fix.get() == null || last.getTime() > fix.get().getTime())) fix.set(last);
                locations.requestLocationUpdates(p, 2000, 0, listener, Looper.getMainLooper());
            } catch (Exception ignored) {
            }
        }
    }

    /** What the pages can call, as window.LoraApp. */
    class Bridge {
        @JavascriptInterface
        public String position() {
            Location l = fix.get();
            if (l == null) return "{}";
            double age = (System.currentTimeMillis() - l.getTime()) / 1000.0;
            return String.format(java.util.Locale.ROOT, "{\"lat\":%.7f,\"lon\":%.7f,\"accuracy_m\":%.1f,\"age_s\":%.0f}",
                    l.getLatitude(), l.getLongitude(), l.getAccuracy(), age);
        }

        /** Which way the phone faces; true north once it has a position, magnetic before that. */
        @JavascriptInterface
        public String heading() {
            double h = magnetic;
            if (Double.isNaN(h) || System.currentTimeMillis() - turnedAt > 2000) return "{}";
            Location l = fix.get();
            if (l != null) {
                h += new GeomagneticField((float) l.getLatitude(), (float) l.getLongitude(),
                        (float) l.getAltitude(), System.currentTimeMillis()).getDeclination();
            }
            return String.format(java.util.Locale.ROOT, "{\"heading\":%.1f,\"true_north\":%b}", (h + 360) % 360, l != null);
        }

        @JavascriptInterface
        public String version() {
            try {
                return getPackageManager().getPackageInfo(getPackageName(), 0).versionName;
            } catch (Exception e) {
                return "";
            }
        }
    }

    // --- menu, back button, lifecycle ---------------------------------------------------------------

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        menu.add(0, 1, 0, "Reload");
        menu.add(0, 2, 0, "Change receiver");
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        if (item.getItemId() == 1 && receiver != null) {
            web.reload();
            return true;
        }
        if (item.getItemId() == 2) {
            showSetup("Type the receiver's address, or search this network.");
            return true;
        }
        return super.onOptionsItemSelected(item);
    }

    @Override
    public void onBackPressed() {
        if (web.getParent() != null && web.canGoBack()) {
            web.goBack();
        } else if (web.getParent() != null) {
            showSetup("Connected to " + receiver + ". Connect to another receiver, or go back to it.");
            backButton.setText("Back to " + receiver);
            backButton.setVisibility(View.VISIBLE);
        } else {
            super.onBackPressed();
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        web.onPause();
        if (locations != null) locations.removeUpdates(listener);
        if (sensors != null) sensors.unregisterListener(compass);
    }

    @Override
    protected void onResume() {
        super.onResume();
        web.onResume();
        sensors = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        if (rotation != null) sensors.registerListener(compass, rotation, SensorManager.SENSOR_DELAY_UI);
        if (receiver != null && web.getParent() != null) startLocation();
    }

    int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }
}
