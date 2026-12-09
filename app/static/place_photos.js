
/* =====================================================
   VEHICLE-AWARE JOURNEY PREDICTOR
   VERIFIED LOCATION PHOTOS + BEAUTIFUL PLACEHOLDERS
   ===================================================== */

const WIKIMEDIA_API =
    "https://commons.wikimedia.org/w/api.php";

const PHOTO_CACHE_PREFIX = "journey_verified_photo_v3_";
const PHOTO_CACHE_DAYS = 7;


/* =====================================================
   1. CLEAN LOCATION NAME
   ===================================================== */

function getSimplePlaceName(place) {

    if (!place) return "Unknown Location";

    return place
        .split(",")[0]
        .trim()
        .replace(/\s+/g, " ");
}


/* =====================================================
   2. NORMALIZE LOCATION TEXT
   ===================================================== */

function normalizePhotoText(text) {

    return String(text || "")
        .toLowerCase()
        .replace(/[^a-z0-9\s]/g, " ")
        .replace(/\s+/g, " ")
        .trim();
}


/* =====================================================
   3. PHOTO CACHE
   ===================================================== */

function getCachedPhoto(place) {

    try {

        const key =
            PHOTO_CACHE_PREFIX + normalizePhotoText(place);

        const saved = localStorage.getItem(key);

        if (!saved) return null;

        const item = JSON.parse(saved);

        const age = Date.now() - item.savedAt;

        if (age > PHOTO_CACHE_DAYS * 86400000) {

            localStorage.removeItem(key);
            return null;
        }

        return item.photo;

    } catch (error) {

        console.warn("Photo cache error:", error);
        return null;
    }
}


function saveCachedPhoto(place, photo) {

    try {

        const key =
            PHOTO_CACHE_PREFIX + normalizePhotoText(place);

        localStorage.setItem(key, JSON.stringify({

            photo: photo,
            savedAt: Date.now()

        }));

    } catch (error) {

        console.warn("Could not save photo:", error);
    }
}


/* =====================================================
   4. CHECK PHOTO RELEVANCE
   ===================================================== */

function scorePhoto(page, placeName) {

    const title = normalizePhotoText(
        page.title.replace(/^File:/i, "")
    );

    const description =
        page.imageinfo?.[0]?.extmetadata?.ImageDescription?.value || "";

    const metadata = normalizePhotoText(description);

    const place = normalizePhotoText(placeName);

    let score = 0;

    if (title.includes(place)) {
        score += 100;
    }

    if (metadata.includes(place)) {
        score += 35;
    }

    const words = place.split(" ").filter(Boolean);

    words.forEach(word => {

        if (word.length > 2 && title.includes(word)) {
            score += 15;
        }

    });

    const unwantedWords = [

        "logo",
        "icon",
        "map",
        "flag",
        "diagram",
        "chart",
        "signature",
        "poster",
        "advertisement"

    ];

    unwantedWords.forEach(word => {

        if (title.includes(word)) {
            score -= 100;
        }

    });

    return score;
}


/* =====================================================
   5. SEARCH FOR AN EXACT LOCATION PHOTO
   ===================================================== */

async function searchLocationPhoto(placeName) {

    const cached = getCachedPhoto(placeName);

    if (cached) {
        return cached;
    }

    const params = new URLSearchParams({

        action: "query",
        generator: "search",

        gsrsearch: `"${placeName}"`,
        gsrnamespace: "6",
        gsrlimit: "30",
        gsrsort: "relevance",

        prop: "imageinfo",
        iiprop: "url|extmetadata",
        iiurlwidth: "1000",

        format: "json",
        origin: "*"

    });

    try {

        const response = await fetch(
            `${WIKIMEDIA_API}?${params.toString()}`,
            { signal: AbortSignal.timeout(15000) }
        );

        if (!response.ok) {
            throw new Error("Photo service unavailable.");
        }

        const data = await response.json();

        const pages = Object.values(
            data.query?.pages || {}
        );

        const candidates = pages.filter(page => {

            const info = page.imageinfo?.[0];

            return (
                info?.thumburl &&
                info?.descriptionurl
            );

        });

        if (!candidates.length) {
            return null;
        }

        candidates.sort((a, b) => {

            return (
                scorePhoto(b, placeName) -
                scorePhoto(a, placeName)
            );

        });

        const bestPhoto = candidates[0];

        const bestScore = scorePhoto(
            bestPhoto,
            placeName
        );

        // Reject weak or unrelated results.
        if (bestScore < 100) {
            return null;
        }

        const info = bestPhoto.imageinfo[0];

        const photo = {

            image: info.thumburl,

            title: bestPhoto.title.replace(/^File:/i, ""),

            source: info.descriptionurl,

            licence:
                info.extmetadata?.LicenseShortName?.value ||
                "See source page"

        };

        saveCachedPhoto(placeName, photo);

        return photo;

    } catch (error) {

        console.error(
            "Location photo search failed:",
            error
        );

        return null;
    }
}


/* =====================================================
   6. GET PHOTO
   ===================================================== */

async function getLocationPhoto(place) {

    const name = getSimplePlaceName(place);

    if (!name) return null;

    return await searchLocationPhoto(name);
}


/* =====================================================
   7. CREATE BEAUTIFUL PLACEHOLDER
   ===================================================== */

function createPlaceholder(place, label, type) {

    const placeholder = document.createElement("div");

    placeholder.className =
        `photo-placeholder ${type}`;

    const icon = document.createElement("div");

    icon.className = "placeholder-icon";

    icon.textContent =
        type === "start-placeholder" ? "📍" : "🏁";

    const title = document.createElement("h3");

    title.textContent = place;

    const subtitle = document.createElement("p");

    subtitle.textContent = label;

    const status = document.createElement("span");

    status.className = "placeholder-status";

    status.textContent = "Location photo unavailable";

    placeholder.appendChild(icon);
    placeholder.appendChild(title);
    placeholder.appendChild(subtitle);
    placeholder.appendChild(status);

    return placeholder;
}


/* =====================================================
   8. CREATE PHOTO CARD
   ===================================================== */

function createPhotoCard(place, photo) {

    const card = document.createElement("div");

    card.className = "photo-card";

    const heading = document.createElement("h4");

    heading.textContent =
        place.label + ": " + place.name;

    const imageArea = document.createElement("div");

    imageArea.className = "photo-image-area";

    if (photo) {

        const img = document.createElement("img");

        img.src = photo.image;

        img.alt = "Photograph of " + place.name;

        img.loading = "lazy";

        img.referrerPolicy = "no-referrer";

        imageArea.appendChild(img);

        img.onerror = function() {

            imageArea.replaceChildren(
                createPlaceholder(
                    place.name,
                    place.label,
                    place.type
                )
            );

        };

    } else {

        imageArea.appendChild(
            createPlaceholder(
                place.name,
                place.label,
                place.type
            )
        );

    }

    const info = document.createElement("div");

    info.className = "photo-info";

    info.appendChild(heading);

    if (photo) {

        const title = document.createElement("p");

        title.textContent = photo.title;

        info.appendChild(title);

        const licence = document.createElement("p");

        licence.textContent =
            "Licence: " + photo.licence;

        info.appendChild(licence);

        const link = document.createElement("a");

        link.href = photo.source;

        link.target = "_blank";

        link.rel = "noopener noreferrer";

        link.className = "photo-source";

        link.textContent =
            "View photo and licence details";

        info.appendChild(link);

    } else {

        const message = document.createElement("p");

        message.textContent =
            "You can explore this location on the journey map.";

        info.appendChild(message);

    }

    card.appendChild(imageArea);

    card.appendChild(info);

    return card;
}


/* =====================================================
   9. ADD PHOTO SECTION STYLES
   ===================================================== */

function addPhotoStyles() {

    if (document.getElementById("smartPhotoStyles")) {
        return;
    }

    const style = document.createElement("style");

    style.id = "smartPhotoStyles";

    style.textContent = `

        #placePhotos {
            display: none;
            margin-top: 28px;
            padding: 25px;
            border-radius: 20px;
            background: #ffffff;
            box-shadow: 0 8px 28px rgba(15, 23, 42, 0.10);
        }

        #placePhotos h3 {
            margin: 0 0 20px;
            color: #172554;
            font-size: 22px;
        }

        .photo-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 22px;
            align-items: stretch;
        }

        .photo-card {
            min-width: 0;
            overflow: hidden;
            border: 1px solid #dbe3f0;
            border-radius: 17px;
            background: #ffffff;
            display: flex;
            flex-direction: column;
        }

        .photo-image-area {
            width: 100%;
            height: 245px;
            overflow: hidden;
            background: #e2e8f0;
        }

        .photo-image-area img {
            width: 100%;
            height: 100%;
            display: block;
            object-fit: cover;
        }

        .photo-info {
            padding: 16px;
            flex: 1;
        }

        .photo-info h4 {
            margin: 0 0 10px;
            color: #172554;
            font-size: 17px;
        }

        .photo-info p {
            margin: 8px 0;
            color: #475569;
            font-size: 13px;
            overflow-wrap: anywhere;
        }

        .photo-source {
            display: inline-block;
            margin-top: 8px;
            color: #1d4ed8;
            font-weight: bold;
            font-size: 13px;
            text-decoration: none;
        }

        .photo-source:hover {
            text-decoration: underline;
        }

        .photo-placeholder {
            width: 100%;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            padding: 15px;
            color: white;
        }

        .start-placeholder {
            background: linear-gradient(
                135deg,
                #075985,
                #2563eb,
                #38bdf8
            );
        }

        .destination-placeholder {
            background: linear-gradient(
                135deg,
                #7c2d12,
                #c2410c,
                #fb923c
            );
        }

        .placeholder-icon {
            font-size: 42px;
            margin-bottom: 10px;
        }

        .photo-placeholder h3 {
            color: white !important;
            font-size: 23px !important;
            margin: 0 0 8px !important;
            overflow-wrap: anywhere;
        }

        .photo-placeholder p {
            color: #ffffff !important;
            font-size: 13px;
            margin: 0 0 12px;
        }

        .placeholder-status {
            display: inline-block;
            background: rgba(255,255,255,0.18);
            border: 1px solid rgba(255,255,255,0.5);
            padding: 7px 12px;
            border-radius: 30px;
            font-size: 11px;
            font-weight: bold;
        }

        @media (max-width: 650px) {

            .photo-grid {
                grid-template-columns: 1fr;
            }

            .photo-image-area {
                height: 220px;
            }

        }

    `;

    document.head.appendChild(style);
}


/* =====================================================
   10. DISPLAY BOTH LOCATION CARDS
   ===================================================== */

let photoRequestNumber = 0;

async function loadPlacePhotos(start, destination) {

    const section =
        document.getElementById("placePhotos");

    const grid =
        document.getElementById("photoGrid");

    if (!section || !grid) {

        console.error("Photo section not found.");

        return;
    }

    addPhotoStyles();

    const requestNumber = ++photoRequestNumber;

    section.style.display = "block";

    const places = [

        {
            name: getSimplePlaceName(start),
            label: "Starting Location",
            type: "start-placeholder"
        },

        {
            name: getSimplePlaceName(destination),
            label: "Destination",
            type: "destination-placeholder"
        }

    ];

    // Show both placeholders immediately.
    // This prevents one card from appearing blank.

    grid.innerHTML = "";

    places.forEach(place => {

        grid.appendChild(
            createPhotoCard(place, null)
        );

    });

    // Search for both photos.

    const photos = await Promise.all(

        places.map(place =>
            getLocationPhoto(place.name)
        )

    );

    // Do not overwrite a newer journey's photos.

    if (requestNumber !== photoRequestNumber) {
        return;
    }

    // Replace placeholders only when suitable photos exist.

    grid.innerHTML = "";

    places.forEach((place, index) => {

        const card = createPhotoCard(
            place,
            photos[index]
        );

        grid.appendChild(card);

    });

}
