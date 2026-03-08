$(document).ready(function () {
    // Show spinner on form submission across the site
    $('form').on('submit', function () {
        if (!$(this).hasClass('no-spinner')) {
            $('.loader-overlay').css('display', 'flex');
        }
    });

    // Handle AJAX request for training models on Preview page
    $('#train-btn').on('click', function (e) {
        e.preventDefault();
        $('.loader-overlay').css('display', 'flex');
        $('.loader-text').text('Initializing training process...');

        // Start polling the status
        let pollInterval = setInterval(function () {
            $.get('/training_status', function (data) {
                if (data && data.message) {
                    $('.loader-text').text(data.message + ' (' + data.progress + '%)');
                }
            });
        }, 1000); // poll every 1 second

        $.ajax({
            type: 'POST',
            url: '/train',
            success: function (response) {
                clearInterval(pollInterval);
                $('.loader-overlay').css('display', 'none');
                if (response.success) {
                    alert(response.message);
                    window.location.href = '/prediction';
                } else {
                    alert("Error: " + response.message);
                }
            },
            error: function () {
                clearInterval(pollInterval);
                $('.loader-overlay').css('display', 'none');
                alert("An error occurred during training.");
            }
        });
    });
});
