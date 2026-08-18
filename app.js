let reels = [];


// ---------------------------------------------------------
// Load sample Reels
// ---------------------------------------------------------

async function loadReels() {

    try {

        const response =
            await fetch("/api/reels");

        reels = await response.json();

        displayReels();

    } catch (error) {

        console.error(error);

        alert(
            "Could not connect to the backend."
        );
    }
}


// ---------------------------------------------------------
// Display Reels
// ---------------------------------------------------------

function displayReels() {

    const container =
        document.getElementById(
            "reelContainer"
        );

    container.innerHTML = "";

    reels.forEach(reel => {

        const card =
            document.createElement("div");

        card.className = "reel";

        card.dataset.id = reel.id;

        card.innerHTML = `

            <input
                type="checkbox"
                value="${reel.id}"
            >

            <div class="reel-id">
                ${reel.id}
            </div>

            <h3>
                ${reel.title}
            </h3>

            <p>
                ${reel.description}
            </p>

            <div class="stats">

                <span class="stat">
                    ${Math.round(reel.watch * 100)}% watched
                </span>

                <span class="stat">
                    ${reel.category}
                </span>

                ${
                    reel.liked
                    ? '<span class="stat">❤️ Liked</span>'
                    : ""
                }

                ${
                    reel.saved
                    ? '<span class="stat">🔖 Saved</span>'
                    : ""
                }

            </div>

        `;


        card.addEventListener(
            "click",
            () => {

                const checkbox =
                    card.querySelector(
                        "input"
                    );

                checkbox.checked =
                    !checkbox.checked;

                card.classList.toggle(
                    "selected",
                    checkbox.checked
                );
            }
        );


        container.appendChild(card);

    });
}


// ---------------------------------------------------------
// Get recommendation
// ---------------------------------------------------------

async function getRecommendation() {

    const selected =
        document.querySelectorAll(
            ".reel input:checked"
        );


    const selectedIds =
        Array.from(selected)
            .map(input => input.value);


    if (selectedIds.length < 2) {

        alert(
            "Please select at least 2 Reels."
        );

        return;
    }


    const button =
        document.getElementById(
            "recommendButton"
        );


    button.disabled = true;

    button.textContent =
        "🧠 Analyzing...";


    try {

        const response =
            await fetch(
                "/api/recommend",
                {
                    method: "POST",

                    headers: {
                        "Content-Type":
                            "application/json"
                    },

                    body: JSON.stringify({
                        reel_ids: selectedIds
                    })
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            throw new Error(
                data.error ||
                "Recommendation failed."
            );
        }


        document.getElementById(
            "currentReel"
        ).textContent =
            data.current_reel;


        document.getElementById(
            "interest"
        ).textContent =
            data.interest_detected;


        document.getElementById(
            "why"
        ).textContent =
            data.why;


        document.getElementById(
            "recommended"
        ).textContent =
            data.recommended_tech_reel;


        document.getElementById(
            "category"
        ).textContent =
            data.category;


        document.getElementById(
            "whyRecommendation"
        ).textContent =
            data.why_this_recommendation;


        document.getElementById(
            "difficulty"
        ).textContent =
            data.difficulty;


        document.getElementById(
            "confidence"
        ).textContent =
            data.confidence;


        document.getElementById(
            "aiMode"
        ).textContent =
            data.ai_mode;


        document.getElementById(
            "result"
        ).classList.remove(
            "hidden"
        );


        document
            .getElementById("result")
            .scrollIntoView({
                behavior: "smooth"
            });


    } catch (error) {

        console.error(error);

        alert(
            "Error: " + error.message
        );

    } finally {

        button.disabled = false;

        button.textContent =
            "✨ Analyze Interests";
    }
}


// ---------------------------------------------------------
// Start
// ---------------------------------------------------------

loadReels();